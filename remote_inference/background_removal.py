"""Background removal using BiRefNet."""
import base64
import io
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Mapping, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
from PIL import Image
import requests
from pydantic import HttpUrl


BROWSER_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/138.0.0.0 Safari/537.36"
    )
}
IMAGE_DOWNLOAD_TIMEOUT = (
    float(os.getenv("IMAGE_DOWNLOAD_CONNECT_TIMEOUT_SECONDS", "5")),
    float(os.getenv("IMAGE_DOWNLOAD_READ_TIMEOUT_SECONDS", "15")),
)

# Hugging Face model id and commit, for both weights and remote code. Pinned
# 2026-12-28; update deliberately after testing. Another checkpoint (for
# example ZhengPeng7/BiRefNet_dynamic, trained for any aspect ratio) would be
# a change to these two constants plus its own pre-processing check.
BIREFNET_MODEL_ID = "ZhengPeng7/BiRefNet"
BIREFNET_REVISION = "ee8863f3d5a45cee9a24359528309b5b8b8ced06"

MODEL_INPUT_SIZE = (1024, 1024)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
# Letterbox fill: the ImageNet mean colour, which normalises to about zero.
LETTERBOX_FILL = tuple(round(channel * 255) for channel in IMAGENET_MEAN)

RESIZE_MODES = ("squash", "pad")
# "default" calls PIL's resize without a filter, as this module always has.
# Pillow 11 then uses bicubic for the 8-bit mask, so "default" and "bicubic"
# give the same pixels; "default" is kept so the call itself is unchanged.
MASK_RESAMPLE_FILTERS = {
    "default": None,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}
# How the model's 0-1 prediction becomes the 8-bit mask:
#   truncate8 - torchvision ToPILImage at 1024 (x*255, truncated), then
#               upscale the 8-bit mask; the original behaviour.
#   round8    - round to 8 bits at 1024, then upscale, as the BiRefNet
#               author's handler.py does.
#   float     - upscale the float prediction, then round to 8 bits once.
MASK_PRECISIONS = ("truncate8", "round8", "float")


@dataclass(frozen=True)
class BackgroundRemovalSettings:
    """Optional output-quality switches; the defaults keep today's output."""
    refine_foreground: bool = False
    resize_mode: str = "squash"
    mask_resample: str = "default"
    mask_precision: str = "truncate8"
    autocast: bool = True


def _env_bool(env: Mapping[str, str], name: str, default: bool) -> bool:
    value = env.get(name, "").strip().lower()
    if value == "":
        return default
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise RuntimeError(f"{name} must be true or false")


def _env_choice(env: Mapping[str, str], name: str, choices, default: str) -> str:
    value = env.get(name, "").strip().lower() or default
    if value not in choices:
        raise RuntimeError(f"{name} must be one of {tuple(choices)}")
    return value


def load_settings(env: Optional[Mapping[str, str]] = None) -> BackgroundRemovalSettings:
    """Read the background removal switches from the environment."""
    env = os.environ if env is None else env
    return BackgroundRemovalSettings(
        refine_foreground=_env_bool(env, "BACKGROUND_REMOVAL_REFINE_FOREGROUND", False),
        resize_mode=_env_choice(env, "BACKGROUND_REMOVAL_RESIZE_MODE", RESIZE_MODES, "squash"),
        mask_resample=_env_choice(
            env, "BACKGROUND_REMOVAL_MASK_RESAMPLE", MASK_RESAMPLE_FILTERS, "default"
        ),
        mask_precision=_env_choice(
            env, "BACKGROUND_REMOVAL_MASK_PRECISION", MASK_PRECISIONS, "truncate8"
        ),
        autocast=_env_bool(env, "BACKGROUND_REMOVAL_AUTOCAST", True),
    )


def letterbox(
    image: Image.Image,
    size: Tuple[int, int] = MODEL_INPUT_SIZE,
    fill: Tuple[int, int, int] = LETTERBOX_FILL,
) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
    """Scale the long side to fit, centre on a filled canvas.

    Returns the canvas and the (left, top, right, bottom) box the image
    occupies on it.
    """
    width, height = image.size
    scale = min(size[0] / width, size[1] / height)
    new_width = max(1, min(size[0], round(width * scale)))
    new_height = max(1, min(size[1], round(height * scale)))
    left = (size[0] - new_width) // 2
    top = (size[1] - new_height) // 2
    canvas = Image.new("RGB", size, fill)
    # Bilinear, as torchvision's Resize uses for PIL images in squash mode.
    canvas.paste(image.resize((new_width, new_height), Image.Resampling.BILINEAR), (left, top))
    return canvas, (left, top, left + new_width, top + new_height)


def resize_mask(
    mask: Image.Image, size: Tuple[int, int], resample: Optional[int] = None
) -> Image.Image:
    """Resize a mask; without a filter this is PIL's default resize."""
    if resample is None:
        return mask.resize(size)
    return mask.resize(size, resample)


def unletterbox_mask(
    mask: Image.Image,
    box: Tuple[int, int, int, int],
    size: Tuple[int, int],
    resample: Optional[int] = None,
) -> Image.Image:
    """Crop the letterboxed region out of a model-size mask and resize it."""
    return resize_mask(mask.crop(box), size, resample)


def postprocess_mask(
    pred: torch.Tensor,
    size: Tuple[int, int],
    box: Optional[Tuple[int, int, int, int]] = None,
    resample: Optional[int] = None,
    precision: str = "truncate8",
) -> Image.Image:
    """Turn a (H, W) 0-1 CPU prediction into an 8-bit mask of the given size.

    box is the letterbox region to crop out first, if the input was padded.
    """
    if precision == "truncate8":
        mask = transforms.ToPILImage()(pred)
    elif precision == "round8":
        mask = Image.fromarray(pred.float().mul(255).round().byte().numpy(), "L")
    elif precision == "float":
        values = Image.fromarray(pred.float().numpy(), "F")
        if box is not None:
            values = values.crop(box)
        values = values.resize(size, Image.Resampling.BICUBIC if resample is None else resample)
        scaled = np.asarray(values) * 255
        return Image.fromarray(np.clip(scaled, 0, 255).round().astype(np.uint8), "L")
    else:
        raise ValueError(f"unknown mask precision: {precision}")
    if box is not None:
        return unletterbox_mask(mask, box, size, resample)
    return resize_mask(mask, size, resample)


def preprocess(
    image: Image.Image,
    resize_mode: str = "squash",
    size: Tuple[int, int] = MODEL_INPUT_SIZE,
) -> Tuple[torch.Tensor, Optional[Tuple[int, int, int, int]]]:
    """Build the model input tensor (C, H, W) and the letterbox box, if any."""
    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    if resize_mode == "squash":
        # The reference BiRefNet pre-processing, and this service's original.
        return to_tensor(transforms.Resize(size)(image)), None
    if resize_mode == "pad":
        canvas, box = letterbox(image, size)
        return to_tensor(canvas), box
    raise ValueError(f"unknown resize mode: {resize_mode}")


# Foreground colour estimation.
#
# Adapted from refine_foreground / FB_blur_fusion_foreground_estimator_* in
# image_proc.py of https://github.com/ZhengPeng7/BiRefNet (MIT licence,
# Copyright (c) 2024 ZhengPeng; read at commit 375e8554, 2025-06-30), itself
# based on https://github.com/Photoroom/fast-foreground-estimation ("Approximate
# Fast Foreground Colour Estimation", Germer et al., ICIP 2021). The maths is
# the same two-pass blur fusion (radius 90, then 6). Changes here: the box
# blur uses cumulative sums so its cost does not grow with the radius, the
# work runs one colour channel and one horizontal strip at a time so GPU
# memory stays bounded on large phone photos, values are rounded (not
# truncated) back to 8 bits, and fully opaque pixels keep their exact
# original colour.

FOREGROUND_BLUR_RADIUS = 90
FOREGROUND_FINE_RADIUS = 6
# Strip height in rows; each strip carries a halo wider than the reach of
# both passes (radius/2 + fine radius/2), so strips match a whole-image pass.
FOREGROUND_STRIP_ROWS = 1024
FOREGROUND_STRIP_HALO = FOREGROUND_BLUR_RADIUS // 2 + FOREGROUND_FINE_RADIUS + 2


def mean_blur(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Box blur of a (H, W) tensor with replicated edges.

    Same windows as upstream's mean_blur and cv2.blur (for even sizes, one
    more pixel after the centre than before), computed with cumulative sums.
    """
    before = kernel_size // 2 - 1 if kernel_size % 2 == 0 else kernel_size // 2
    after = kernel_size // 2
    height, width = x.shape
    padded = F.pad(x[None, None], (before, after, before, after), mode="replicate")[0, 0]
    sums = F.pad(torch.cumsum(padded, dim=0), (0, 0, 1, 0))
    rows = sums[kernel_size:kernel_size + height] - sums[:height]
    del padded, sums
    sums = F.pad(torch.cumsum(rows, dim=1), (1, 0))
    del rows
    blurred = sums[:, kernel_size:kernel_size + width] - sums[:, :width]
    return blurred.div_(kernel_size * kernel_size)


def _blur_fusion_pass(image, foreground, background, alpha, blurred_alpha, radius):
    """One pass of upstream's FB_blur_fusion_foreground_estimator, one channel."""
    blurred_fg = mean_blur(foreground * alpha, radius).div_(blurred_alpha + 1e-5)
    blurred_bg = mean_blur(background * (1 - alpha), radius).div_((1 - blurred_alpha) + 1e-5)
    estimate = image - alpha * blurred_fg - (1 - alpha) * blurred_bg
    estimate.mul_(alpha).add_(blurred_fg).clamp_(0, 1)
    return estimate, blurred_bg


def _estimate_foreground_strip(image: np.ndarray, alpha: np.ndarray, device: str) -> np.ndarray:
    """Foreground colours for an (H, W, 3) uint8 strip and (H, W) uint8 alpha."""
    alpha_t = torch.from_numpy(np.array(alpha)).to(device).float().div_(255)
    blurred_alpha = mean_blur(alpha_t, FOREGROUND_BLUR_RADIUS)
    blurred_alpha_fine = mean_blur(alpha_t, FOREGROUND_FINE_RADIUS)
    out = np.empty_like(image)
    for channel in range(3):
        image_c = torch.from_numpy(np.array(image[:, :, channel])).to(device).float().div_(255)
        fg, bg = _blur_fusion_pass(
            image_c, image_c, image_c, alpha_t, blurred_alpha, FOREGROUND_BLUR_RADIUS
        )
        fg, _ = _blur_fusion_pass(
            image_c, fg, bg, alpha_t, blurred_alpha_fine, FOREGROUND_FINE_RADIUS
        )
        del bg
        out[:, :, channel] = fg.mul_(255).round_().to(torch.uint8).cpu().numpy()
        del image_c, fg
    return out


def _estimate_foreground_array(image: np.ndarray, alpha: np.ndarray, device: str) -> np.ndarray:
    height = image.shape[0]
    out = np.empty_like(image)
    for top in range(0, height, FOREGROUND_STRIP_ROWS):
        bottom = min(height, top + FOREGROUND_STRIP_ROWS)
        start = max(0, top - FOREGROUND_STRIP_HALO)
        stop = min(height, bottom + FOREGROUND_STRIP_HALO)
        strip = _estimate_foreground_strip(image[start:stop], alpha[start:stop], device)
        out[top:bottom] = strip[top - start:bottom - start]
    return out


def refine_foreground(image: Image.Image, mask: Image.Image, device: str = "cpu") -> Image.Image:
    """Replace edge colours with estimated foreground colours.

    Pixels where the mask is fully opaque are returned unchanged. On CUDA
    out-of-memory the work is redone on the CPU.
    """
    rgb = np.asarray(image.convert("RGB"))
    alpha = np.asarray(mask.convert("L"))
    if alpha.shape != rgb.shape[:2]:
        raise ValueError("mask and image sizes differ")
    try:
        out = _estimate_foreground_array(rgb, alpha, device)
    except torch.cuda.OutOfMemoryError:
        print("Foreground refinement ran out of GPU memory; retrying on CPU")
        torch.cuda.empty_cache()
        out = _estimate_foreground_array(rgb, alpha, "cpu")
    opaque = alpha == 255
    out[opaque] = rgb[opaque]
    return Image.fromarray(out, "RGB")


class BackgroundRemover:
    def __init__(self):
        """Initialize the BiRefNet model."""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"BackgroundRemover initializing with device: {self.device}")
        if self.device == "cuda":
            print(f"CUDA device name: {torch.cuda.get_device_name()}")
            print(f"CUDA memory allocated: {torch.cuda.memory_allocated()/1e9:.2f} GB")
            print(f"CUDA memory cached: {torch.cuda.memory_reserved()/1e9:.2f} GB")
            # Pin memory for faster data transfer to GPU
            torch.cuda.empty_cache()
            torch.backends.cudnn.benchmark = True
        self.model = None
        self.image_size = MODEL_INPUT_SIZE
        self.settings = load_settings()
        print(f"Background removal settings: {self.settings}")

    def load_model(self):
        """Load the BiRefNet model if not already loaded."""
        if self.model is None:
            print("Loading BiRefNet model...")
            load_start = time.time()
            self.model = AutoModelForImageSegmentation.from_pretrained(
                BIREFNET_MODEL_ID,
                revision=BIREFNET_REVISION,
                trust_remote_code=True
            )
            torch.set_float32_matmul_precision(['high', 'highest'][0])
            self.model.to(self.device)
            self.model.eval()
            load_time = time.time() - load_start
            print(f"Model loaded in {load_time:.2f}s")
            if self.device == "cuda":
                print(f"CUDA memory after model load: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    def load_image_from_url(self, url: Union[str, HttpUrl]) -> Image.Image:
        """Load an image from a URL."""
        # Standard request without streaming for reliability
        response = requests.get(
            str(url),
            headers=BROWSER_REQUEST_HEADERS,
            timeout=IMAGE_DOWNLOAD_TIMEOUT
        )
        response.raise_for_status()
        image_bytes = io.BytesIO(response.content)
        return Image.open(image_bytes).convert('RGB')

    def extract_object(self, image: Union[str, HttpUrl, Image.Image]) -> Tuple[Image.Image, Image.Image]:
        """
        Extract object from image using BiRefNet.
        
        Args:
            image: URL string, file path, or PIL Image
            
        Returns:
            tuple: (extracted_image, mask)
                - extracted_image: PIL Image with transparency
                - mask: PIL Image of the mask
        """
        start_time = time.time()
        self.load_model()
        print(f"\nProcessing image on {self.device}...")
        
        # Download time measurement
        download_start = time.time()
        if isinstance(image, (str, HttpUrl)):
            if str(image).startswith(('http://', 'https://')):
                source_image = self.load_image_from_url(image)
            else:
                source_image = Image.open(image).convert('RGB')
        elif isinstance(image, Image.Image):
            source_image = image
        else:
            raise ValueError("image must be a URL string, file path, or PIL Image")
        download_time = time.time() - download_start
        print(f"Download time: {download_time:.2f}s")

        # Preprocessing time measurement
        preprocess_start = time.time()
        settings = self.settings
        input_tensor, letterbox_box = preprocess(source_image, settings.resize_mode, self.image_size)
        input_tensor = input_tensor.unsqueeze(0).to(self.device, non_blocking=True)
        preprocess_time = time.time() - preprocess_start
        print(f"Preprocess time: {preprocess_time:.2f}s")
        
        # Inference
        # BACKGROUND_REMOVAL_AUTOCAST=false runs plain FP32, which may be faster
        # on Pascal GPUs (no tensor cores; slow FP16 arithmetic).
        precision_context = torch.cuda.amp.autocast() if settings.autocast else nullcontext()
        with torch.no_grad(), precision_context:
            inference_start = time.time()
            preds = self.model(input_tensor)[-1].sigmoid()
            # Keep on GPU for post-processing
            inference_time = time.time() - inference_start
            print(f"Inference time: {inference_time:.2f}s")
            if self.device == "cuda":
                print(f"CUDA memory during inference: {torch.cuda.memory_allocated()/1e9:.2f} GB")
        
        # Post-processing time measurement
        postprocess_start = time.time()
        pred = preds[0].squeeze()
        if pred.device.type != "cpu":  # cuda in production; mps in local comparisons
            pred = pred.cpu()
        mask = postprocess_mask(
            pred,
            source_image.size,
            letterbox_box,
            MASK_RESAMPLE_FILTERS[settings.mask_resample],
            settings.mask_precision,
        )
        # As in the BiRefNet author's handler.py: estimate foreground colours,
        # then attach the mask as alpha.
        if settings.refine_foreground:
            refine_start = time.time()
            source_image = refine_foreground(source_image, mask, self.device)
            print(f"Foreground refinement time: {time.time() - refine_start:.2f}s")
        source_image.putalpha(mask)
        postprocess_time = time.time() - postprocess_start
        print(f"Postprocess time: {postprocess_time:.2f}s")
        
        total_time = time.time() - start_time
        print(f"Total processing time: {total_time:.2f}s")
        
        return source_image, mask

    def remove_background(self, image_url: HttpUrl) -> Tuple[io.BytesIO, str]:
        """
        Remove background from image at URL and return buffer.
        
        Returns:
            Tuple[BytesIO, str]: (image_buffer, mime_type)
                - image_buffer: BytesIO object containing the PNG image
                - mime_type: MIME type of the image (always "image/png")
        """
        try:
            # Process image and get result
            result_image, _ = self.extract_object(image_url)

            # Crop out excess transparent area
            # Get bounding box of non-transparent pixels
            bbox = result_image.getbbox()
            if bbox:
                result_image = result_image.crop(bbox)
            else:
                print("No non-transparent pixels found, returning original image")
            
            # Convert to buffer
            img_buffer = io.BytesIO()
            result_image.save(img_buffer, format="PNG")
            img_buffer.seek(0)
            
            return img_buffer, "image/png"
            
        except requests.RequestException as e:
            raise ValueError(f"Failed to fetch image: {str(e)}")
        except Exception as e:
            raise ValueError(f"Failed to process image: {str(e)}")


# Global instance for reuse
_background_remover = None

def get_background_remover() -> BackgroundRemover:
    """Get singleton instance of BackgroundRemover."""
    global _background_remover
    if _background_remover is None:
        _background_remover = BackgroundRemover()
    return _background_remover

def remove_background(image_url: HttpUrl) -> Tuple[io.BytesIO, str]:
    """
    Remove background from image at URL and return buffer.
    
    Returns:
        Tuple[BytesIO, str]: (image_buffer, mime_type)
            - image_buffer: BytesIO object containing the PNG image
            - mime_type: MIME type of the image (always "image/png")
    """
    remover = get_background_remover()
    return remover.remove_background(image_url)
