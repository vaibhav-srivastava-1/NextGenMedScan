import io

import numpy as np
import pytest
from PIL import Image

from app.imaging.preprocess import (
    TARGET_SIDE,
    apply_clahe,
    clean_image,
    decode_raster,
    fit_longest_side,
    save_png,
    smooth_3x3,
)


def test_smooth_and_clahe_change_a_gradient():
    gradient = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    smoothed = smooth_3x3(gradient)
    assert smoothed.shape == gradient.shape
    assert not np.array_equal(gradient, smoothed)
    equalized = apply_clahe(smoothed)
    assert not np.array_equal(smoothed, equalized)


def test_clean_image_is_512_grayscale():
    wide = np.zeros((100, 400), dtype=np.uint8)
    wide[:, 200:] = 220
    cleaned = clean_image(wide)
    assert cleaned.shape == (TARGET_SIDE, TARGET_SIDE)
    assert cleaned.dtype == np.uint8
    fitted = fit_longest_side(wide)
    assert fitted.shape == (TARGET_SIDE, TARGET_SIDE)
    assert fitted[:, 0].max() == 0
    assert fitted[:, -1].max() > 0


def test_jpeg_exif_is_gone_after_decode_and_save(tmp_path):
    image = Image.new("RGB", (80, 40), (30, 30, 30))
    exif = Image.Exif()
    exif[0x010F] = "SecretCamera"
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    raw = buffer.getvalue()
    assert b"SecretCamera" in raw
    raster = decode_raster(raw, "jpeg")
    assert raster.shape == (40, 80)
    out = tmp_path / "cleaned.png"
    save_png(clean_image(raster), out)
    reloaded = Image.open(out)
    assert reloaded.getexif() == {}
    assert b"SecretCamera" not in out.read_bytes()


def test_dicom_pixels_are_read_and_patient_name_is_dropped(tmp_path):
    payload = _minimal_dicom()
    assert b"HiddenPatient" in payload
    raster = decode_raster(payload, "dicom")
    assert raster.shape == (8, 8)
    assert raster.max() == 255
    out = tmp_path / "dicom.png"
    save_png(raster, out)
    assert b"HiddenPatient" not in out.read_bytes()


def test_clean_image_rejects_color_arrays():
    with pytest.raises(Exception):
        clean_image(np.zeros((4, 4, 3), dtype=np.uint8))


def test_decode_raster_rejects_clearly_coloured_original():
    image = Image.new("RGB", (32, 32), (20, 100, 180))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    with pytest.raises(Exception, match="Clearly coloured"):
        decode_raster(buffer.getvalue(), "png")


def _minimal_dicom() -> bytes:
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1"
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()
    dataset = Dataset()
    dataset.file_meta = file_meta
    dataset.is_little_endian = True
    dataset.is_implicit_VR = False
    dataset.PatientName = "HiddenPatient"
    dataset.Rows = 8
    dataset.Columns = 8
    dataset.BitsAllocated = 8
    dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.PixelRepresentation = 0
    dataset.PixelData = bytes(range(64))
    buffer = io.BytesIO()
    dataset.save_as(buffer, write_like_original=False)
    return buffer.getvalue()
