"""Pinned public sources; upstream MD5 checks detect corruption, not authenticity."""

SOURCES = {
    "experimental": {
        "file": "experimental_test_set.pkl",
        "bytes": 1329340,
        "md5": "56bed6de4121b6af80567d7b856a6c83",
    },
    "ladder": {
        "file": "simulated_SSIM_test_set.pkl",
        "bytes": 1052906581,
        "md5": "5ead6d36c9a12de27d9cc72bd96057a6",
    },
    "training": {
        "file": "dataset.pkl",
        "bytes": 5981153392,
        "md5": "475a89a994b175cf422228c4970fd1f2",
    },
}
for source in SOURCES.values():
    source["url"] = (
        "https://zenodo.org/api/records/10887716/files/" + source["file"] + "/content"
    )
