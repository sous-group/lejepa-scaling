"""ViewPreparer equals the reference ViewBuilder photometrics plus the previous flip code."""
import pytest

import data as datamod

torch = pytest.importorskip('torch')


def reference_views(builder, batch):
    """Transcribed from the previous main.py prepare_levjepa2_reference_views (post-RPP steps)."""
    global_view = batch["global_frame"].float().div_(255.0)
    local_views = batch["local_frames"].permute(1, 0, 2, 3, 4, 5).float().div_(255.0)
    clips, views = global_view.shape[0], local_views.shape[0]
    global_flip = (torch.rand(clips, device=global_view.device) < builder.flip_p).view(clips, 1, 1, 1, 1)
    local_flip = (torch.rand(views, clips, device=local_views.device) < builder.flip_p).view(views, clips, 1, 1, 1, 1)
    global_view = torch.where(global_flip, global_view.flip(-1), global_view)
    local_views = torch.where(local_flip, local_views.flip(-1), local_views)
    local_views = builder.jitter(local_views)
    return builder.normalize(global_view), builder.normalize(local_views)


@pytest.mark.parametrize('seed', [0, 1, 99])
def test_view_preparation_matches_reference(reference, seed):
    ref_data = reference('vendor/le-vjepa-2/data.py', 'ref_levjepa2_data')
    builder = ref_data.ViewBuilder(num_local=6, global_size=224, local_size=96, global_scale=(0.8, 1.0),
                                   local_scale=(0.02, 0.4), flip_p=0.5, jitter_p=0.8, gray_p=0.2)
    preparer = datamod.build_view_preparer(torch.device('cpu'), dict(
        hflip=True, color_jitter=[0.4, 0.4, 0.2], color_jitter_prob=0.8, grayscale_prob=0.2,
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    generator = torch.Generator().manual_seed(seed)
    batch = dict(global_frame=torch.randint(0, 256, (4, 3, 3, 8, 8), dtype=torch.uint8, generator=generator),
                 local_frames=torch.randint(0, 256, (4, 6, 3, 3, 4, 4), dtype=torch.uint8, generator=generator))
    torch.manual_seed(seed)
    expected_global, expected_local = reference_views(builder, dict(batch))
    torch.manual_seed(seed)
    actual_global, actual_local = preparer(dict(batch))
    assert torch.equal(expected_global, actual_global)
    assert torch.equal(expected_local, actual_local)
    assert actual_local.shape == (6, 4, 3, 3, 4, 4)
    # the uint8 inputs are left untouched (the pipeline slot buffer is reused)
    assert batch['global_frame'].dtype == torch.uint8


def test_hflip_disabled_gives_flip_probability_zero():
    preparer = datamod.build_view_preparer(torch.device('cpu'), dict(
        hflip=False, color_jitter=[0.4, 0.4, 0.2], color_jitter_prob=0.8, grayscale_prob=0.2,
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    assert preparer.flip_p == 0.0
