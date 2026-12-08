"""Path resolution contract of get_image_path, independent of image loading."""

from xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn import get_image_path


def test_petrel_cluster_url_returned_as_is_with_media_root():
    # Petrel cluster URLs already carry the cluster name, bucket, and key; they
    # must not be joined with media_root.
    url = "h_cluster:s3://bucket/key.jpg"
    assert get_image_path(url, "/data") == url


def test_petrel_cluster_url_returned_as_is_without_media_root():
    url = "h_cluster:s3://bucket/key.jpg"
    assert get_image_path(url, "") == url


def test_relative_local_path_joins_media_root():
    assert get_image_path("images/a.jpg", "/data") == "/data/images/a.jpg"


def test_absolute_local_path_returned_as_is():
    assert get_image_path("/data/images/a.jpg", "/media/root") == "/data/images/a.jpg"


def test_plain_s3_url_returned_as_is_with_empty_media_root():
    assert get_image_path("s3://bucket/key.jpg", "") == "s3://bucket/key.jpg"
