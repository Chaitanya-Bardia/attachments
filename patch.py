import os

file_path = "main.py"
with open(file_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

new_content = """    def __init__(self, model_path=None):
        self.segmentation_model = ResNetUNet().to(DEVICE)
        if model_path and os.path.exists(model_path):
            try:
                self.segmentation_model.load_state_dict(
                    torch.load(model_path, map_location=DEVICE, weights_only=False)
                )
                print(f"✅ Optic disc segmentation model loaded from {model_path}")
            except Exception as e:
                print(f"⚠️ Could not load model from {model_path}: {e}")
        else:
            print("⚠️ Using randomly initialized model - please provide trained model path")
        self.segmentation_model.eval()

    def preprocess_image(self, image_array, target_size=(256, 256)):
        h, w = image_array.shape[:2]
        scale = min(target_size[0]/h, target_size[1]/w)
        new_h, new_w = int(h * scale), int(w * scale)
        image_resized = cv2.resize(image_array, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        image_padded = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
        y_offset = (target_size[0] - new_h) // 2
        x_offset = (target_size[1] - new_w) // 2
        image_padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = image_resized
        transform = A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
        augmented = transform(image=image_padded)
        return augmented["image"].unsqueeze(0).to(DEVICE), (scale, x_offset, y_offset, new_w, new_h)

    def predict_optic_disc(self, image_tensor, original_shape, transform_params):
        with torch.no_grad():
            output = self.segmentation_model(image_tensor)
            pred_masks = output.cpu().squeeze().numpy()
            
            if len(pred_masks.shape) == 3:
                disc_mask = (pred_masks[0] > 0.5).astype(np.uint8)
                cup_mask = (pred_masks[1] > 0.5).astype(np.uint8)
            else:
                disc_mask = (pred_masks > 0.5).astype(np.uint8)
                cup_mask = np.zeros_like(disc_mask)
            
            # Transform back to original size
            scale, x_offset, y_offset, new_w, new_h = transform_params
            disc_mask_cropped = disc_mask[y_offset:y_offset+new_h, x_offset:x_offset+new_w]
            
            original_h, original_w = original_shape[:2]
            disc_mask_original = cv2.resize(disc_mask_cropped, (original_w, original_h), 
                                        interpolation=cv2.INTER_NEAREST)
            
            # FIX: Check if mask is horizontal and correct it
            if np.sum(disc_mask_original) > 0:
                contours, _ = cv2.findContours(disc_mask_original, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    aspect_ratio = w / h
                    
                    print(f"Detected mask aspect ratio: {aspect_ratio:.2f}")
                    
                    # If too horizontal (aspect ratio > 1.5), create a circular mask instead
                    if aspect_ratio > 1.5:
                        print("⚠️ Fixing horizontal mask - creating circular mask")
                        
                        M = cv2.moments(largest_contour)
                        if M["m00"] > 0:
                            center_x = int(M["m10"] / M["m00"])
                            center_y = int(M["m01"] / M["m00"])
                            
                            area = cv2.contourArea(largest_contour)
                            radius = int(np.sqrt(area / np.pi) * 0.6)
                            
                            disc_mask_original = np.zeros((original_h, original_w), dtype=np.uint8)
                            cv2.circle(disc_mask_original, (center_x, center_y), radius, 1, -1)
                            print(f"Created circular mask at ({center_x}, {center_y}) with radius {radius}")
            
            cup_mask_original = cv2.resize(cup_mask_cropped, (original_w, original_h), 
                                        interpolation=cv2.INTER_NEAREST)
            
            return disc_mask_original, cup_mask_original
\n"""

lines = lines[:970] + [new_content] + lines[1034:]

with open(file_path, 'w', encoding='utf-8') as f:
    f.writelines(lines)
