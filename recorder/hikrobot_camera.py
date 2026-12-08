"""Capture USB3 Vision frames through Hikrobot's MVS Python bindings."""

from __future__ import annotations

import ctypes as ct
import importlib
import logging
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

MODEL = "MV-CE050-30UC"
LOG = logging.getLogger(__name__)


def _sdk():
    location = Path(os.environ.get("JESTER_MVS_PYTHON", Path.home() / ".local/share/jester/mvs/MvImport"))
    sys.path.insert(0, str(location))
    try:
        return importlib.import_module("MvCameraControl_class")
    except (ImportError, OSError) as exc:
        raise OSError(f"Cannot load the Hikrobot MVS SDK from {location}: {exc}") from exc
    finally:
        sys.path.pop(0)


def _check(result: int, operation: str) -> None:
    if result:
        raise OSError(f"Hikrobot {operation} failed (0x{result & 0xffffffff:08x}).")


def _text(array) -> str:
    return bytes(array).split(b"\x00", 1)[0].decode(errors="replace")


def capture_frames(selector: str, stop):
    mvs = _sdk()
    cam = mvs.MvCamera()
    with ExitStack() as cleanup:
        _check(cam.MV_CC_Initialize(), "SDK initialization")
        cleanup.callback(cam.MV_CC_Finalize)
        devices = mvs.MV_CC_DEVICE_INFO_LIST()
        _check(cam.MV_CC_EnumDevices(mvs.MV_USB_DEVICE, devices), "USB discovery")
        matches = []
        for index in range(devices.nDeviceNum):
            device = ct.cast(devices.pDeviceInfo[index], ct.POINTER(mvs.MV_CC_DEVICE_INFO)).contents
            usb = device.SpecialInfo.stUsb3VInfo
            if selector in (_text(usb.chModelName), _text(usb.chSerialNumber)):
                matches.append(device)
        if len(matches) != 1:
            raise OSError(f"Expected one Hikrobot camera matching {selector}. Found {len(matches)}.")
        _check(cam.MV_CC_CreateHandle(matches[0]), "handle creation")
        cleanup.callback(cam.MV_CC_DestroyHandle)
        _check(cam.MV_CC_OpenDevice(mvs.MV_ACCESS_Exclusive, 0), "open")
        cleanup.callback(cam.MV_CC_CloseDevice)
        for key, value in (("TriggerMode", mvs.MV_TRIGGER_MODE_OFF), ("ExposureAuto", 2), ("GainAuto", 2)):
            previous = mvs.MVCC_ENUMVALUE()
            if cam.MV_CC_GetEnumValue(key, previous) == 0 and cam.MV_CC_SetEnumValue(key, value) == 0:
                cleanup.callback(cam.MV_CC_SetEnumValue, key, previous.nCurValue)
            else:
                LOG.warning("Hikrobot could not set %s. Using the current camera setting.", key)
        _check(cam.MV_CC_StartGrabbing(), "start capture")
        cleanup.callback(cam.MV_CC_StopGrabbing)

        frame = mvs.MV_FRAME_OUT()
        deadline = time.monotonic() + 4
        while not stop.is_set():
            result = cam.MV_CC_GetImageBuffer(frame, 500)
            captured_at = time.monotonic()
            if result:
                if captured_at >= deadline:
                    _check(result, "frame capture")
                continue
            try:
                info = frame.stFrameInfo
                # The SDK writes to a new array so each published image owns its memory.
                image = np.empty((info.nHeight, info.nWidth, 3), dtype=np.uint8)
                params = mvs.MV_CC_PIXEL_CONVERT_PARAM_EX()
                params.nWidth, params.nHeight = info.nWidth, info.nHeight
                params.pSrcData, params.nSrcDataLen = frame.pBufAddr, info.nFrameLen
                params.enSrcPixelType = info.enPixelType
                params.enDstPixelType = mvs.PixelType_Gvsp_BGR8_Packed
                params.pDstBuffer = image.ctypes.data_as(ct.POINTER(ct.c_ubyte))
                params.nDstBufferSize = image.nbytes
                _check(cam.MV_CC_ConvertPixelTypeEx(params), "color conversion")
                if params.nDstLen != image.nbytes:
                    raise OSError("Hikrobot returned an incomplete image.")
            finally:
                cam.MV_CC_FreeImageBuffer(frame)
            deadline = captured_at + 4
            yield captured_at, image
