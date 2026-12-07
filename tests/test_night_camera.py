import numpy as np
from PIL import Image
import pytest

from reproduction.camera_augmentation import CameraAugmentation, validate_profile


def test_operations_preserve_geometry_and_finite_pixels_and_no_new_light():
    profile=dict(version=1,status='exploratory',conditions=['night'],probability=1.,
        operations={'bloom':dict(threshold=[.8,.8],strength=[.8,.8],radius=[3.,3.])})
    aug=CameraAugmentation(profile)
    black=Image.new('RGB',(31,47))
    np.testing.assert_array_equal(aug.apply(black,seed=7,condition='night'),black)
    profile['operations']={'motion_blur':dict(length=[7,7],angle=[0.,0.])}
    impulse=np.zeros((31,31,3),np.uint8);impulse[15,15]=255
    actual=np.asarray(CameraAugmentation(profile).apply(Image.fromarray(impulse),seed=8,condition='night'))
    assert actual.shape==impulse.shape and np.isfinite(actual).all()
    assert np.count_nonzero(actual[15])>3 and np.count_nonzero(actual[:,15])==3
    profile['operations']={'noise':dict(shot_peak=[0,100],read_std=[0,.01])}
    with pytest.raises(ValueError): validate_profile(profile)
