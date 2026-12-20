import numpy as np
from vagrant_moses.images import D81, d81, mfm
from vagrant_moses.images.sector import SectorError as E
from vagrant_moses.images.mfmcap import MfmDisk


def test_tracks_roundtrip_with_errors():
    rng = np.random.default_rng(5)
    image = D81(rng.integers(0, 256, (3200, 256), np.uint8))
    pairs = {
        100: E.HEADER_NOT_FOUND,
        202: E.HEADER_CHECKSUM,
        304: E.DATA_NOT_FOUND,
        406: E.DATA_CHECKSUM,
    }
    for row, err in pairs.items():
        image.errors[row : row + 2] = err
        if err != E.DATA_CHECKSUM:
            image.data[row : row + 2] = 0
    image.errors[500], image.errors[501] = E.OK, E.DATA_CHECKSUM
    media = d81.to_tracks(image)
    assert len(media) == 160 and all(
        len(m[0]) == mfm.TRACK_BYTES for m in media.values()
    )
    data, mark = media[(0, 1)]
    rec = mfm.decode_track(data, mark, True).sectors
    assert (rec["h"] == 0).all() and (rec["c"] == 0).all()
    back = d81.from_decodes(MfmDisk.from_media("d81", media).tracks)
    expect = image.errors.copy()
    expect[500] = E.DATA_CHECKSUM
    assert np.array_equal(back.errors, expect)
    assert np.array_equal(back.data, image.data)
