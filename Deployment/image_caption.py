from transformers import AutoProcessor, BlipForConditionalGeneration
import torch
from PIL import Image
from text_classifier import predict_text

# Set device globally
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model and processor
processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
model = model.to(device)


def generate_caption(image):

    # Preprocess image
    inputs = processor(images=image, return_tensors="pt")
    pixel_values = inputs.pixel_values.to(device)
    
    # Generate caption
    with torch.no_grad():
        generated_ids = model.generate(pixel_values=pixel_values, max_length=50)
    
    caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return caption


def classify_image(image_or_path):
    """Generate a caption for an image and classify the caption text.

    Returns a dict with 'caption', 'label', 'confidence'.
    """
    if isinstance(image_or_path, Image.Image):
        image = image_or_path
    else:
        image = Image.open(image_or_path).convert("RGB")

    caption = generate_caption(image)
    label, confidence = predict_text(caption)
    return {"caption": caption, "label": label, "confidence": confidence}

# Demo mode - run if executed directly
if __name__ == "__main__":
    # Load image
    image_path = "image.png"
    image = Image.open(image_path).convert("RGB")
    
    # Generate caption
    generated_caption = generate_caption(image)
    print("Caption:", generated_caption)
