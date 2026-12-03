"""Bounded GPU checks on one MI355X: real decode, cross-blob parity, views, model, isolation."""
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
if torch.version.hip is None or not torch.cuda.is_available():
    pytest.skip('requires a ROCm GPU', allow_module_level=True)

import checkpoint as ckpt
import data as datamod
import decode
import model as modeling
import run
import sampling

ROOT = Path(__file__).resolve().parents[1]
CFG = run.load_config(ROOT / 'config.yaml')
MANIFEST, IDENTITY = sampling.load_manifest(ROOT / CFG['data']['manifest'], verify=False)


@pytest.fixture(scope='module')
def pipeline():
    torch.cuda.set_device(0)
    decode.verify_native_assets()
    pipe = decode.Pipeline(128, 16, device=0, decode_workers=16)
    yield pipe
    pipe.close()


def squash_views(pipe, prepared, seed=0):
    return pipe.process(prepared, global_size=224, local_size=96, local_crops=6, local_scale=(0.02, 0.4),
                        global_scale=(0.8, 1.0), seed=seed)


@pytest.mark.parametrize('start', [49, 57, 63])
def test_cross_blob_decode_matches_separately_decoded_blobs(pipeline, start):
    import lance
    store = Path(MANIFEST['sources'][0]['shard_paths'][0])
    ds = lance.dataset(str(store), version=1)
    metadata = ds.take([0, 1], columns=['source_selection_index', 'source_chunk_index', 'encoded_frames', 'width',
                                        'height', 'offsets', 'pts', 'keyframes']).to_pylist()
    assert metadata[0]['source_selection_index'] == metadata[1]['source_selection_index']
    assert [m['source_chunk_index'] for m in metadata] == [0, 1]
    handles = ds.take_blobs('h264', indices=[0, 1])
    try:
        first_count = 64 - start
        cross = datamod.assemble_packets([datamod.indexed_clip(handles[0], metadata[0], start, first_count),
                                          datamod.indexed_clip(handles[1], metadata[1], 0, 16 - first_count)])
        first = datamod.indexed_clip(handles[0], metadata[0], 48, 16)
        second = datamod.indexed_clip(handles[1], metadata[1], 0, 16)
    finally:
        for handle in handles:
            handle.close()
    prepared = datamod.prepare_batch([cross, first, second], 0)
    squash_views(pipeline, prepared)
    actual = torch.stack([pipeline.copy_decoded_frame_for_validation(i) for i in range(16)])
    expected = torch.stack([pipeline.copy_decoded_frame_for_validation(16 + start - 48 + i) for i in range(first_count)]
                           + [pipeline.copy_decoded_frame_for_validation(32 + i) for i in range(16 - first_count)])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def rank_zero_stream(cls, *args, **kwargs):
    os.environ.update(RANK='0', WORLD_SIZE='8', SLURM_LOCALID='0')
    stream = cls(*args, **kwargs)
    stream._read_executor = ThreadPoolExecutor(max_workers=8)
    stream.rank = 0
    return stream


def test_real_rank_batch_through_views_model_and_backward(pipeline):
    training = rank_zero_stream(datamod.TrainingStream, MANIFEST, rank=0, world_size=8, batch_size=128, seed=0,
                                loader=CFG['loader'], augmentation=CFG['augmentation'])
    prepared = training._prepare(0)
    assert prepared.clips == 128 and prepared.frames == 16
    assert np.all(prepared.widths > 0) and len(prepared.packets) == int(prepared.clip_packet_offsets[-1])
    assert training.request_digests[0]
    views = squash_views(pipeline, prepared, seed=decode.geometry_seed(0, 0, 0))
    assert views.global_frame.shape == (128, 16, 3, 224, 224) and views.local_frames.shape == (128, 6, 16, 3, 96, 96)
    assert views.squash_filter in ('TRIANGULAR', 'BILINEAR')
    batch = dict(global_frame=views.global_frame, local_frames=views.local_frames)
    preparer = datamod.build_view_preparer(torch.device('cuda', 0), CFG['augmentation'])
    torch.manual_seed(0)
    torch.set_float32_matmul_precision('high')
    net = modeling.LeVJEPA(modeling.build_encoder(CFG['model']), modeling.build_projector(CFG['model'], CFG['projector'])).cuda()
    sigreg = modeling.build_sigreg(CFG['loss']['sigreg']).cuda()
    modeling.compile_encoder(net.encoder, CFG['compilation'])
    with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
        g, l = preparer(batch)
        assert g.dtype == torch.float32 and g.shape == (128, 16, 3, 224, 224) and l.shape == (6, 128, 16, 3, 96, 96)
        output = modeling.multiview_objective(net(g, l), sigreg, 0.06, world_size=1)
        output['loss'].backward()
    assert all(torch.isfinite(output[name]) for name in modeling.METRIC_NAMES)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    training._read_executor.shutdown()


def test_validation_streams_fixed_windows_and_isolation(pipeline):
    for index in range(4):
        stream = rank_zero_stream(datamod.ValidationStream, MANIFEST, index, rank=0, world_size=8, batch_size=128,
                                  seed=index * 1_000_003, loader=CFG['loader'], augmentation=CFG['augmentation'])
        assert stream.total_batches == 2
        first = stream._prepare(0)
        again = stream._prepare(0)
        assert first.target_pts.tolist() == again.target_pts.tolist() and first.clips == 128
        stream._read_executor.shutdown()
    # validation isolation: EMA swap + BatchNorm buffer restore + forked RNG leave training state untouched
    torch.manual_seed(0)
    net = modeling.LeVJEPA(modeling.build_encoder(dict(CFG['model'], depth=1, expected_encoder_parameters=None)), modeling.build_projector(CFG['model'], CFG['projector'])).cuda()
    ema = ckpt.EncoderEMA(net.encoder, decay=0.99, device='cuda')
    with torch.no_grad():
        for p in net.encoder.parameters():
            p.add_(0.01)
    before = {k: v.detach().clone() for k, v in net.state_dict().items()}
    rng_before = ckpt.rng_state()
    buffers = {k: v.detach().cpu().clone() for k, v in net.projector.named_buffers()}
    ema.swap_in(net.encoder)
    net.eval(); net.encoder.train(True); net.projector.train(True)
    with torch.random.fork_rng(devices=[0]), torch.no_grad(), modeling.disable_drop_path(net.encoder):
        torch.manual_seed(5)
        net(torch.randn(2, 16, 3, 224, 224, device='cuda'), torch.randn(6, 2, 16, 3, 96, 96, device='cuda'))
    with torch.no_grad():
        current = dict(net.projector.named_buffers())
        for k, v in buffers.items():
            current[k].copy_(v.to(current[k].device))
    net.train(); ema.swap_out(net.encoder)
    for k, v in before.items():
        assert torch.equal(v, net.state_dict()[k]), k
    assert ckpt.rng_state()['cuda'].tolist() == rng_before['cuda'].tolist()


def test_compiled_encoder_matches_eager_bf16():
    """Isolate compiled attention/DropPath backward from loader and objective."""
    from copy import deepcopy
    cfg=dict(implementation='c1_vit_v1',img_size=32,patch_size=4,num_frames=4,tubelet_size=1,
             residual_dim=64,depth=2,num_heads=2,mlp_ratio=4.,use_rope=True,
             attn_mode='block_causal',token_drop_rate=.5,drop_path_rate=.2)
    eager=modeling.build_encoder(cfg).cuda().train()
    compiled=deepcopy(eager)
    modeling.compile_encoder(compiled,CFG['compilation'])
    x=torch.randn(8,3,4,32,32,device='cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        compiled(x).square().mean().backward()
    compiled.zero_grad(set_to_none=True)
    outputs=[]
    for enc in (eager,compiled):
        torch.manual_seed(123); torch.cuda.manual_seed_all(123)
        xx=x.clone().requires_grad_()
        with torch.autocast('cuda',dtype=torch.bfloat16):
            yy=enc(xx)
            loss=(yy*torch.linspace(-1,1,64,device='cuda')).square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in enc.parameters())
        outputs.append((yy.detach(),xx.grad.detach(),[p.grad.detach() for p in enc.parameters()]))
    torch.testing.assert_close(outputs[0][0],outputs[1][0],rtol=.02,atol=.02)
    torch.testing.assert_close(outputs[0][1],outputs[1][1],rtol=.03,atol=2e-4)
    for a,b in zip(outputs[0][2],outputs[1][2]):
        torch.testing.assert_close(a,b,rtol=.03,atol=2e-3)


@pytest.mark.parametrize('scale',['L','H','G'])
def test_production_rank_shape_memory_feasibility(scale):
    """One physical rank, six locals, FP32 parameters and BF16 activations."""
    import sampling
    from copy import deepcopy
    cfg=deepcopy(CFG); cfg['model'].update(sampling.MODEL_PRESETS[scale]); cfg['model']['scale']='ViT-'+scale
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    net=modeling.LeVJEPA(modeling.build_encoder(cfg['model']),modeling.build_projector(cfg['model'],cfg['projector'])).cuda()
    global_view=torch.randn(128,16,3,224,224,device='cuda')
    local_views=torch.randn(6,128,16,3,96,96,device='cuda')
    reg=modeling.build_sigreg(cfg['loss']['sigreg']).cuda()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        output=modeling.multiview_objective(net(global_view,local_views),reg,.06,1)
    output['loss'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print(f'{scale}: allocated_peak_gib={torch.cuda.max_memory_allocated()/2**30:.3f}',flush=True)
    del net,reg,output,global_view,local_views
    torch.cuda.empty_cache()
