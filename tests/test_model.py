"""C1 encoder parity and preservation of the seven-embedding, six-pair objective."""
from functools import partial
from pathlib import Path
import pytest
import torch
import model as modeling
import sampling

SMALL = dict(implementation='c1_vit_v1', img_size=16, patch_size=4, num_frames=4,
             residual_dim=64, num_heads=2, depth=2, tubelet_size=1, mlp_ratio=4.,
             use_rope=True, attn_mode='block_causal', token_drop_rate=.5, drop_path_rate=.2)


@pytest.fixture(scope='module')
def old(reference):
    return reference('reference_encoder.py', 'c1_reference')


@pytest.fixture(scope='module',autouse=True)
def threads():
    before=torch.get_num_threads(); torch.set_num_threads(1); yield; torch.set_num_threads(before)


@pytest.mark.parametrize('scale',list(sampling.MODEL_PRESETS))
def test_production_parameters_and_optimizer_tensor_shapes(scale):
    cfg=dict(SMALL,patch_size=16,**sampling.MODEL_PRESETS[scale])
    with torch.device('meta'):
        net=modeling.build_encoder(cfg)
    assert sum(p.numel() for p in net.parameters())==cfg['expected_encoder_parameters']
    assert net.patch_embed.proj.weight.ndim==5 and net.cls_token.ndim==3
    assert all(isinstance(block.norm1,torch.nn.LayerNorm) for block in net.blocks)
    assert isinstance(net.blocks[0].mlp.act,torch.nn.GELU)
    assert not hasattr(net.blocks[0].attn,'q_norm')


@pytest.mark.parametrize('training,drop',[(True,.2),(True,0.),(False,.2)])
def test_initialization_forward_and_gradients_match_c1(old,training,drop):
    cfg=dict(SMALL,drop_path_rate=drop)
    kwargs=dict(img_size=16,patch_size=4,num_frames=4,tubelet_size=1,embed_dim=64,depth=2,num_heads=2,
                mlp_ratio=4,qkv_bias=True,norm_layer=partial(torch.nn.LayerNorm,eps=1e-6),use_rope=True,
                token_drop_rate=.5,drop_path_rate=drop,attn_mode='block_causal')
    torch.manual_seed(2); expected=old.VisionTransformer(**kwargs).train(training)
    torch.manual_seed(2); actual=modeling.build_encoder(cfg).train(training)
    assert expected.state_dict().keys()==actual.state_dict().keys()
    for k,v in expected.state_dict().items():
        torch.testing.assert_close(v,actual.state_dict()[k],rtol=0,atol=0)
    x=torch.randn(4,3,4,16,16)
    outputs=[]
    for net in (expected,actual):
        torch.manual_seed(31); xx=x.clone().requires_grad_(True)
        y=net(xx); (y*torch.linspace(-1,1,64)).square().mean().backward()
        outputs.append((y,xx.grad,[p.grad for p in net.parameters()]))
    for a,b in zip(outputs[0][:2],outputs[1][:2]):
        torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
    for a,b in zip(outputs[0][2],outputs[1][2]):
        torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)


def test_causal_mask_and_cls(old):
    ids=torch.tensor([[0,3,4,8,12,15],[15,12,8,4,3,0]])
    mask=modeling.build_block_causal_mask(4,2,2,token_ids=ids)[:,0]
    assert mask[:,0].all() and not mask[:,1:,0].any()
    expected=(ids//4)[:,:,None]>=(ids//4)[:,None,:]
    assert torch.equal(mask[:,1:,1:],expected)
    assert torch.equal(mask,old.build_block_causal_mask(4,2,2,token_ids=ids)[:,0])


def test_sparse_and_dense_tokens_and_validation_restoration():
    net=modeling.build_encoder(dict(SMALL,patch_size=16,num_frames=16,token_drop_rate=.95)).train()
    with torch.no_grad():
        for side,n in ((224,158),(96,30)):
            assert net(torch.randn(1,3,16,side,side)).shape==(1,n,64)
        with pytest.raises(RuntimeError,match='sentinel'):
            with modeling.disable_drop_path(net):
                assert net.training and all(not b.drop_path.training for b in net.blocks)
                raise RuntimeError('sentinel')
        assert all(b.drop_path.training for b in net.blocks)
        net.eval()
        assert net(torch.randn(1,3,8,224,224)).shape==(1,1569,64)


def test_wrapper_preserves_view_order_and_encoder_gradients():
    torch.manual_seed(1)
    enc=modeling.build_encoder(SMALL)
    net=modeling.LeVJEPA(enc,modeling.Projector(64,32,16))
    g,l=torch.randn(3,4,3,16,16),torch.randn(6,3,4,3,8,8)
    z=net(g,l)
    assert z.shape==(7,3,16)
    modeling.multiview_objective(z,modeling.SIGReg(num_proj=16),.06,1)['loss'].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_projector_sigreg_and_loss_are_unchanged(reference):
    ref = reference('reference_model.py', 'training_reference')
    torch.manual_seed(2); a=ref.Projector(64,32,16)
    torch.manual_seed(2); b=modeling.Projector(64,32,16)
    x=torch.randn(7,3,64)
    torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)
    results=[]
    for cls,fn in ((ref.SIGReg,ref.multiview_objective),(modeling.SIGReg,modeling.multiview_objective)):
        z=torch.randn(7,3,16,generator=torch.Generator().manual_seed(9)).requires_grad_()
        torch.manual_seed(5); out=fn(z,cls(num_proj=16),.06,1); out['loss'].backward()
        results.append((out,z.grad))
    for k in modeling.METRIC_NAMES:
        torch.testing.assert_close(results[0][0][k],results[1][0][k],rtol=0,atol=0)
    torch.testing.assert_close(results[0][1],results[1][1],rtol=0,atol=0)


@pytest.mark.parametrize('local_views', [1, 6, 10])
def test_local_only_prediction_loss_and_gradients(local_views):
    """Independent local-pair calculation catches a changed denominator or stop-gradient."""
    projections = torch.randn(local_views + 1, 3, 8, requires_grad=True)
    class ZeroRegularizer(torch.nn.Module):
        def forward(self, x):
            return x.sum() * 0
    output = modeling.multiview_objective(projections, ZeroRegularizer(), 0.06, 1)
    expected = sum((projections[0] - view).square().mean() for view in projections[1:]) / local_views
    torch.testing.assert_close(output['pred_loss'], expected)
    actual_grad, = torch.autograd.grad(output['loss'], projections, retain_graph=True)
    expected_grad, = torch.autograd.grad(expected, projections)
    torch.testing.assert_close(actual_grad, expected_grad)
    assert actual_grad[0].abs().sum() > 0
    all_view_mean = (projections[0:1] - projections).square().mean()
    torch.testing.assert_close(output['pred_loss'], all_view_mean * (local_views + 1) / local_views)


@pytest.mark.parametrize('scale',list(sampling.MODEL_PRESETS))
def test_compute_subset_counts_match_actual_encoder(scale):
    import yaml
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'config.yaml').read_text())
    cfg['model'].update(sampling.MODEL_PRESETS[scale]); cfg['model']['scale']='ViT-'+scale
    with torch.device('meta'):
        encoder=modeling.build_encoder(cfg['model'])
    subset_sizes=[[max(int(128*(1-b.drop_path.drop_prob)),1),max(int(768*(1-b.drop_path.drop_prob)),1)] for b in encoder.blocks]
    estimate=sampling.matrix_compute(cfg)
    assert estimate['drop_path_subsets']==subset_sizes
    assert estimate['global_tokens']==158 and estimate['local_tokens']==30
    assert estimate['flops_per_update']==sum(estimate['components'].values())
