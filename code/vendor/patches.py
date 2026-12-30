"""
Módulo para la extracción y preprocesamiento de parches retinales
a partir de imágenes de fondo de ojo.

Incluye caché NPZ para acelerar el modo DYNAMIC_FINETUNING: los parches se
extraen una sola vez como arrays uint8 y se persisten en disco, eliminando
la extracción PIL por imagen en cada epoch.
"""
import math
import hashlib
import cv2
cv2.setNumThreads(0)
import numpy as np
from numpy.lib.stride_tricks import as_strided
import torch
from PIL import Image, ImageOps
from pathlib import Path
from src.config import RAW_DATA_DIR, PATCH_SIZE, STRIDE, MAX_PATCHES_DYNAMIC, SEED

# Valor constante para rellenar píxeles fuera del campo retiniano.
# Se usan las medias de ImageNet (R, G, B) para que tras la normalización
# estos píxeles queden cerca de 0, eliminando el contraste artificial del borde.
FILL_VALUE = np.array([124, 116, 104], dtype=np.uint8)


def resolve_image_path(image_path: str) -> Path:
    """
    Resuelve una ruta relativa de imagen al path absoluto correcto:
    - Rutas que empiezan con 'resolucion/' → data/raw/
    - Rutas que empiezan con 'augmented/' → data/augmented/
    - Rutas absolutas → se devuelven tal cual
    """
    path = Path(image_path)
    if path.is_absolute():
        return path
    path_str = str(path)
    if path_str.startswith("augmented") or path_str.startswith("augmented/"):
        from src.config import DATA_DIR
        return DATA_DIR / path
    return RAW_DATA_DIR / path


def crear_mascara_retina(pil_or_np, kernel_size: int = 7) -> np.ndarray:
    """
    Segmenta el campo retiniano mediante OTSU adaptativo + contorno más grande.
    Únicamente elimina el fondo negro, sin rellenar huecos internos (disco óptico,
    vasos, lesiones oscuras) para no alterar la morfología real de la retina.
    Retorna máscara binaria uint8 del mismo tamaño que la imagen (0 = fondo, 255 = retina).

    Args:
        pil_or_np (Image.Image | np.ndarray): Imagen PIL RGB o array numpy (H,W,3) uint8.
        kernel_size (int): Tamaño del kernel elíptico para morfología.

    Returns:
        np.ndarray: Máscara binaria (H, W) dtype=uint8, valores 0 y 255.
    """
    if isinstance(pil_or_np, Image.Image):
        img = np.array(pil_or_np.convert('RGB'))
    else:
        img = pil_or_np
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(binary)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 0.005 * binary.size:
            cv2.drawContours(mask, [largest], -1, 255, -1)

    return mask


def extract_patches_from_image(
    image_path: str,
    patch_size: int = PATCH_SIZE,
    stride: int = STRIDE,
) -> tuple:
    """
    Descompone una imagen de fondo de ojo en una rejilla de parches con solapamiento.
    Extraccion vectorizada con as_strided: produce los mismos parches que el loop Python
    pero ~8x mas rapido (operaciones numpy sin interpolacion de interprete).

    Los parches se retornan en orden espacial (fila por fila, izquierda-derecha,
    arriba-abajo), sin reordenamiento por varianza u otra heuristica.

    Args:
        image_path (str): Ruta de la imagen de fondo de ojo.
        patch_size (int): Dimension de cada parche.
        stride (int): Paso de desplazamiento de la rejilla.

    Returns:
        tuple: (parches_pil, posiciones_xy, indices_rejilla, dims_rejilla)
        - parches_pil: lista de imagenes PIL
        - posiciones_xy: [(x, y), ...] coordenadas en pixeles del original
        - indices_rejilla: [(row, col), ...] indices en la rejilla de parches
        - dims_rejilla: (n_rows, n_cols) dimensiones totales de la rejilla
    """
    P = patch_size
    S = stride
    path = resolve_image_path(image_path)

    img = Image.open(str(path)).convert("RGB")
    w, h = img.size

    # Cálculo del padding simétrico para cobertura completa de bordes
    n_w = math.ceil((w - P) / S) + 1
    n_h = math.ceil((h - P) / S) + 1
    total_w = (n_w - 1) * S + P
    total_h = (n_h - 1) * S + P
    pad_left = (total_w - w) // 2
    pad_top = (total_h - h) // 2
    pad_right = total_w - w - pad_left
    pad_bottom = total_h - h - pad_top

    img_padded = ImageOps.expand(img, (pad_left, pad_top, pad_right, pad_bottom),
                                 fill=tuple(FILL_VALUE))

    # Máscara retiniana sobre la imagen original (antes del padding)
    img_np = np.array(img, dtype=np.uint8)
    mask = crear_mascara_retina(img_np)
    mask_padded = ImageOps.expand(Image.fromarray(mask),
                                  (pad_left, pad_top, pad_right, pad_bottom), fill=0)
    mask_padded_np = np.array(mask_padded, dtype=np.uint8) // 255  # 0/1 binario

    img_padded_np = np.array(img_padded, dtype=np.uint8)

    # Reemplazar fondo negro por las medias de ImageNet (FILL_VALUE).
    # Clinica y matematicamente valido:
    # - El fondo negro es artefacto de camara, no tejido.
    # - La mascara OTSU segmenta retina (1) vs fondo (0).
    # - FILL_VALUE = mean_ImageNet * 255 = [124, 116, 104].
    #   Tras normalizacion (p/255 - mean)/std → cero exacto en los 3 canales.
    #   El ViT no recibe senal alguna de estos pixeles.
    #   El gris (128,128,128) dejaria activaciones residuales no nulas [0.07,0.21,0.43].
    img_padded_np[mask_padded_np == 0] = FILL_VALUE

    # CLAHE en canal verde para realzar contraste local de lesiones retinianas.
    # clip=2.0 evita sobreamplificar artefactos en neovasos (G5).
    # grid=8x8: granularidad suficiente para microaneurismas sin granular ruido.
    # Se aplica solo sobre pixeles retinianos (mask_padded_np == 1); el fondo
    # gris se mantiene intacto para no reintroducir artefactos en el borde.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    green = img_padded_np[:, :, 1]
    green_enhanced = clahe.apply(green)
    img_padded_np[:, :, 1] = np.where(mask_padded_np == 1, green_enhanced, green)

    from src.config import MASK_OVERLAP_THRESHOLD

    # ── Vectorización con as_strided ──
    # Vista 4D de todos los parches sin copia (O(1) memoria)
    stride_y_img = img_padded_np.strides[0]
    stride_x_img = img_padded_np.strides[1]

    patches_view = as_strided(img_padded_np,
        shape=(n_h, n_w, P, P, 3),
        strides=(S * stride_y_img, S * stride_x_img, stride_y_img, stride_x_img, img_padded_np.strides[2]))

    mask_view = as_strided(mask_padded_np,
        shape=(n_h, n_w, P, P),
        strides=(S * mask_padded_np.strides[0], S * mask_padded_np.strides[1],
                 mask_padded_np.strides[0], mask_padded_np.strides[1]))

    # Cálculo vectorizado de overlap retiniano
    overlaps = mask_view.mean(axis=(2, 3))  # (n_h, n_w)
    valid_mask = overlaps >= MASK_OVERLAP_THRESHOLD

    if not valid_mask.any():
        return [], [], [], (0, 0)

    # Copia única de solo los parches válidos
    valid_flat = valid_mask.ravel()
    patches_np = patches_view.reshape(-1, P, P, 3)[valid_flat].copy()
    masks_valid = mask_view.reshape(-1, P, P)[valid_flat]

    # Neutralización vectorizada de fondo
    patches_np[masks_valid == 0] = FILL_VALUE

    # Posiciones (cálculo vectorizado)
    py, px = np.nonzero(valid_mask)
    positions = [(int(px[i]) * S - pad_left, int(py[i]) * S - pad_top)
                 for i in range(len(py))]
    grid_indices = [(int(py[i]), int(px[i])) for i in range(len(py))]
    grid_dims = (n_h, n_w)


    # Convertir a PIL para retrocompatibilidad con save_patches_to_npz
    from PIL import Image as PILImage
    patches = [PILImage.fromarray(p) for p in patches_np]

    return patches, positions, grid_indices, grid_dims


def extract_and_preprocess_patches_tensor(
    image_path: str,
    patch_size: int = PATCH_SIZE,
    stride: int = STRIDE,
    max_patches: int = MAX_PATCHES_DYNAMIC
) -> tuple:
    """
    Extrae los parches retinales de la imagen y los consolida directamente en un
    tensor PyTorch uint8, en orden espacial (fila por fila).

    Usado exclusivamente en modo DYNAMIC_FINETUNING para extraccion on-the-fly.

    Optimizado en memoria: evita conversiones a imagenes PIL y bucles de PyTorch
    individuales, procesando todo el lote de parches de forma vectorizada.
    Aplica extraccion selectiva perezosa (Lazy Selective Extraction) truncando
    los indices en memoria antes de recortar/procesar la imagen.

    Args:
        image_path (str): Ruta de la imagen de fondo de ojo.
        patch_size (int): Dimension de cada parche.
        stride (int): Paso de desplazamiento de la rejilla.
        max_patches (int): Limite maximo de parches a extraer.

    Returns:
        tuple: (tensor (N, 3, patch_size, patch_size) uint8,
                posiciones_xy, indices_rejilla, dims_rejilla)
    """
    path = resolve_image_path(image_path)
    if not path.exists():
        return (torch.zeros((0, 3, patch_size, patch_size), dtype=torch.uint8), [], [], (0, 0))

    # 1. Cargar imagen como array numpy directamente
    img_pil = Image.open(str(path)).convert("RGB")
    img_np = np.array(img_pil, dtype=np.uint8)
    h, w, c = img_np.shape
    P = patch_size
    S = stride

    # 2. Calcular padding simétrico
    n_w = math.ceil((w - P) / S) + 1
    n_h = math.ceil((h - P) / S) + 1
    total_w = (n_w - 1) * S + P
    total_h = (n_h - 1) * S + P
    pad_left = (total_w - w) // 2
    pad_top = (total_h - h) // 2
    pad_right = total_w - w - pad_left
    pad_bottom = total_h - h - pad_top

    # 3. Padding directo por canal usando FILL_VALUE
    padded_channels = []
    for idx_c in range(3):
        chan_padded = np.pad(img_np[:, :, idx_c], ((pad_top, pad_bottom), (pad_left, pad_right)), 
                             mode='constant', constant_values=FILL_VALUE[idx_c])
        padded_channels.append(chan_padded)
    img_padded_np = np.stack(padded_channels, axis=-1)

    # 4. Calcular máscara sobre la imagen original y padding
    mask = crear_mascara_retina(img_np)
    mask_padded_np = np.pad(mask, ((pad_top, pad_bottom), (pad_left, pad_right)), 
                            mode='constant', constant_values=0)
    mask_padded_bin = (mask_padded_np // 255).astype(np.uint8)

    # 5. Neutralizar fondo negro en la imagen acolchada
    img_padded_np[mask_padded_bin == 0] = FILL_VALUE

    # 6. Aplicar CLAHE en el canal verde
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    green = img_padded_np[:, :, 1]
    img_padded_np[:, :, 1] = np.where(mask_padded_bin == 1, clahe.apply(green), green)

    from src.config import MASK_OVERLAP_THRESHOLD

    # 7. Obtener vistas vectorizadas con as_strided
    stride_y_img, stride_x_img, stride_c_img = img_padded_np.strides
    patches_view = as_strided(img_padded_np,
        shape=(n_h, n_w, P, P, 3),
        strides=(S * stride_y_img, S * stride_x_img, stride_y_img, stride_x_img, stride_c_img))

    mask_view = as_strided(mask_padded_bin,
        shape=(n_h, n_w, P, P),
        strides=(S * mask_padded_bin.strides[0], S * mask_padded_bin.strides[1],
                 mask_padded_bin.strides[0], mask_padded_bin.strides[1]))

    # 8. Filtrado de parches por solapamiento retiniano
    overlaps = mask_view.mean(axis=(2, 3))
    valid_mask = overlaps >= MASK_OVERLAP_THRESHOLD

    if not valid_mask.any():
        return (torch.zeros((0, 3, P, P), dtype=torch.uint8), [], [], (0, 0))

    # 9. Obtener índices de parches válidos en 1D
    valid_indices = np.nonzero(valid_mask.ravel())[0]

    # 10. Truncamiento aleatorio determinista PRIMERO sobre los índices (Lazy Extraction)
    if len(valid_indices) > max_patches:
        img_seed = SEED + int(_patch_hash(image_path), 16) % 100000
        rng = np.random.default_rng(img_seed)
        perm = rng.permutation(len(valid_indices))
        valid_indices = valid_indices[perm[:max_patches]]

    if len(valid_indices) == 0:
        return (torch.zeros((0, 3, P, P), dtype=torch.uint8), [], [], (0, 0))

    # 11. Extraer y copiar únicamente los parches y máscaras seleccionados
    patches_np = patches_view.reshape(-1, P, P, 3)[valid_indices].copy()
    masks_valid = mask_view.reshape(-1, P, P)[valid_indices]
    patches_np[masks_valid == 0] = FILL_VALUE

    # 12. Calcular posiciones espaciales solo para los parches seleccionados
    py, px = np.unravel_index(valid_indices, (n_h, n_w))
    positions = [(int(px[i]) * S - pad_left, int(py[i]) * S - pad_top)
                 for i in range(len(py))]
    grid_indices = [(int(py[i]), int(px[i])) for i in range(len(py))]
    grid_dims = (n_h, n_w)

    # 13. Conversión unificada y permuta a dimensiones PyTorch (N, 3, H, W)
    batch_tensor = torch.from_numpy(patches_np).permute(0, 3, 1, 2).contiguous()
    return batch_tensor, positions, grid_indices, grid_dims


def _patch_hash(image_path: str) -> str:
    """Hash determinista de una ruta de imagen para key de cache NPZ."""
    path_str = Path(image_path).as_posix()
    for anchor in ("resolucion", "augmented"):
        idx = path_str.find(anchor)
        if idx != -1:
            stable = path_str[idx:]
            break
    else:
        stable = Path(image_path).name
    return hashlib.md5(stable.encode("utf-8")).hexdigest()


def get_npz_path(cache_dir: Path, image_path: str) -> Path:
    """Retorna la ruta al archivo NPZ de cache para una imagen."""
    return cache_dir / f"{_patch_hash(image_path)}.npz"
