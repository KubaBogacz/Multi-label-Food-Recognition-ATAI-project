# Allergen Detection System Summary

## 1. Overview
The current model already bakes in an end-to-end allergen safety workflow. We strengthen the ingredient head’s sensitivity to risky ingredients through two complementary levers: (1) targeted data augmentation on allergen-containing classes so the encoder sees “stress-test” versions of risky dishes, and (2) a boosted positive-weight schedule inside the BCE loss so the ingredient head is penalized harder for missing those allergens. Together these cut false negatives without a large recall hit on benign ingredients.

## 2. Changes Made

### 2.1 `config.py`
- **Allergen-Specific Augmentation Settings:**
  - Added parameters for allergen-specific augmentations, such as `ALLERGEN_AUG_BRIGHTNESS`, `ALLERGEN_AUG_CONTRAST`, `ALLERGEN_AUG_HUE`, and `ALLERGEN_AUG_BLUR`.
  - Example:
    ```python
    ALLERGEN_AUG_BRIGHTNESS = 0.2
    ALLERGEN_AUG_CONTRAST = 0.2
    ALLERGEN_AUG_HUE = 0.1
    ALLERGEN_AUG_BLUR = 0.5
    ```
- **Critical Allergen IDs:**
  - Defined `CRITICAL_ALLERGEN_IDS` to specify high-priority allergens.
  - Example:
    ```python
    CRITICAL_ALLERGEN_IDS = [1, 5, 10, 15]  # Example allergen IDs
    ```
- **Allergen-Weighted Loss Configuration:**
  - Added `ALLERGEN_WEIGHT_BOOST` to specify the weight boost for critical allergens.
  - Added `USE_ALLERGEN_WEIGHTED_LOSS` to enable or disable allergen-weighted loss.
  - Example:
    ```python
    ALLERGEN_WEIGHT_BOOST = 2.0
    USE_ALLERGEN_WEIGHTED_LOSS = True
    ```

### 2.2 `model.py`
- **Allergen-Weighted Loss Function:**
  - Added `compute_allergen_pos_weight` function to calculate positive weights for critical allergens.
  - Example:
    ```python
    def compute_allergen_pos_weight(class_counts, critical_allergen_ids, boost_factor):
        pos_weight = torch.ones(len(class_counts))
        for idx in critical_allergen_ids:
            pos_weight[idx] = boost_factor
        return pos_weight
    ```

### 2.3 `dataset.py`
- **Precomputing Allergen Samples:**
  - Added `_precompute_allergen_samples` function to identify samples containing allergens.
  - Example:
    ```python
    def _precompute_allergen_samples(dataset, critical_allergen_ids):
        allergen_samples = []
        for idx, (_, labels) in enumerate(dataset):
            if any(label in critical_allergen_ids for label in labels):
                allergen_samples.append(idx)
        return allergen_samples
    ```
- **Allergen-Specific Augmentations:**
  - Added `_apply_allergen_augmentation` function to apply augmentations to allergen-containing samples.
  - Example:
    ```python
    def _apply_allergen_augmentation(image, augmentations):
        if augmentations.get("brightness"):
            image = TF.adjust_brightness(image, augmentations["brightness"])
        if augmentations.get("contrast"):
            image = TF.adjust_contrast(image, augmentations["contrast"])
        if augmentations.get("hue"):
            image = TF.adjust_hue(image, augmentations["hue"])
        if augmentations.get("blur"):
            image = image.filter(ImageFilter.GaussianBlur(augmentations["blur"]))
        return image
    ```

### 2.4 `train.py`
- **Integration of Allergen-Weighted Loss:**
  - Integrated `compute_allergen_pos_weight` into the training loop to apply allergen-specific weight boosts.
  - Example:
    ```python
    if USE_ALLERGEN_WEIGHTED_LOSS:
        pos_weight = compute_allergen_pos_weight(class_counts, CRITICAL_ALLERGEN_IDS, ALLERGEN_WEIGHT_BOOST)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.BCEWithLogitsLoss()
    ```

## 3. Key Concepts

### 3.1 Allergen-Specific Augmentations
- Augmentations such as Gaussian blur, brightness/contrast shifts, and crop scaling are applied to allergen-containing images to improve model robustness.

### 3.2 Allergen-Weighted Loss
- Critical allergens are assigned higher loss weights using the `ALLERGEN_WEIGHT_BOOST` parameter to reduce false negatives.

### 3.3 Critical Allergen IDs
- High-priority allergens are identified using `CRITICAL_ALLERGEN_IDS` to focus the model's learning on these classes.

## 4. Implementation Steps
1. **Update `config.py`:**
   - Add allergen-specific augmentation settings.
   - Define `CRITICAL_ALLERGEN_IDS`.
   - Configure `ALLERGEN_WEIGHT_BOOST` and `USE_ALLERGEN_WEIGHTED_LOSS`.
2. **Modify `model.py`:**
   - Add `compute_allergen_pos_weight` function.
3. **Update `dataset.py`:**
   - Add `_precompute_allergen_samples` and `_apply_allergen_augmentation` functions.
4. **Edit `train.py`:**
   - Integrate allergen-weighted loss into the training loop.

## 5. Notes
- Ensure that the `CRITICAL_ALLERGEN_IDS` and `ALLERGEN_WEIGHT_BOOST` values are tailored to the specific dataset and use case.
- Test the model thoroughly to ensure that the changes improve allergen detection without introducing overfitting.

## 5. References
- PyTorch Documentation: https://pytorch.org/docs/stable/index.html
- Torchvision Transforms: https://pytorch.org/vision/stable/transforms.html
- PIL ImageFilter: https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html