"""
Google Gemini 2.5 Flash Multi-View Clothing Generator
======================================================
Generates 7 consistent background-free views of a clothing item for 3D reconstruction.

Usage:
    python generate_cloth_views.py \
        --input_image path/to/tshirt.png \
        --api_key YOUR_GEMINI_API_KEY \
        --output_dir output/views/ \
        --clothing_type "Black T-Shirt" \
        --description "Plain black cotton t-shirt with crew neck"
"""

import os
import sys
import time
import base64
import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Tuple
import requests
from PIL import Image
import io


class ClothingViewGenerator:
    """Generate multiple consistent views of clothing using Google Gemini 2.5 Flash."""
    
    # Vertex AI configuration
    VERTEX_AI_PROJECT = "gen-lang-client-0407410836"
    VERTEX_AI_LOCATION = "us-central1"
    
    # View angles to generate
    ANGLES = {
        "front_left_45": "front-left 45-degree angle",
        "left": "direct left side view",
        "back_left_45": "back-left 45-degree angle",
        "back": "direct back view",
        "back_right_45": "back-right 45-degree angle",
        "right": "direct right side view",
        "front_right_45": "front-right 45-degree angle"
    }
    
    def __init__(self, api_key: str, output_dir: str, max_retries: int = 3):
        """
        Initialize the generator.
        
        Args:
            api_key: Not used for Vertex AI (uses service account)
            output_dir: Directory to save generated images
            max_retries: Maximum number of retry attempts for failed requests
        """
        # Initialize Vertex AI
        import os
        from google.cloud import aiplatform
        
        # Set credentials from environment or backend folder
        creds_path = os.path.join(os.path.dirname(__file__), 'vertex-key.json')
        if os.path.exists(creds_path):
            os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = creds_path
        
        aiplatform.init(project=self.VERTEX_AI_PROJECT, location=self.VERTEX_AI_LOCATION)
        
        self.api_key = api_key  # Keep for compatibility
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_retries = max_retries
        
        print(f"✅ Initialized ClothingViewGenerator (Vertex AI)")
        print(f"📁 Output directory: {self.output_dir.absolute()}")
    
    def load_image_as_base64(self, image_path: str) -> Tuple[str, dict]:
        """
        Load image and convert to base64 for API upload.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Tuple of (base64_string, image_info)
        """
        with open(image_path, 'rb') as f:
            image_data = f.read()
        
        # Get image dimensions
        img = Image.open(image_path)
        width, height = img.size
        
        base64_string = base64.b64encode(image_data).decode('utf-8')
        
        image_info = {
            'width': width,
            'height': height,
            'format': img.format,
            'mode': img.mode
        }
        
        print(f"📸 Loaded reference image: {width}x{height} {img.format}")
        return base64_string, image_info
    
    def create_prompt(self, angle_description: str, clothing_type: str, 
                     clothing_description: str) -> str:
        """
        Create a detailed prompt for generating a specific view.
        
        Args:
            angle_description: Description of the camera angle
            clothing_type: Type of clothing (e.g., "T-Shirt", "Hoodie")
            clothing_description: Detailed description of the item
            
        Returns:
            Formatted prompt string
        """
        prompt = f"""Rotate this exact {clothing_type} to show the {angle_description}.

CRITICAL: Keep everything identical to the reference image:
- EXACT same color (if pink, stay pink; if white, stay white)
- EXACT same fabric texture
- EXACT same design/logo placement
- EXACT same lighting and quality

Camera angle: {angle_description}
Background: Transparent (no background)
Quality: Professional product photo

DO NOT change the color, design, or style. Just rotate the viewing angle."""

        return prompt
    
    def generate_view(self, prompt_text: str, input_image_base64: str, 
                     angle_name: str) -> Optional[bytes]:
        """
        Generate a single view using Vertex AI Imagen.
        
        Args:
            prompt_text: Text prompt for generation
            input_image_base64: Base64-encoded reference image
            angle_name: Name of the angle being generated
            
        Returns:
            PNG image bytes or None if failed
        """
        from vertexai.preview.vision_models import ImageGenerationModel
        
        for attempt in range(self.max_retries):
            try:
                print(f"  🔄 Generating {angle_name} with Vertex AI Imagen (attempt {attempt + 1}/{self.max_retries})...")
                
                # Use Vertex AI Imagen 3 with image-to-image editing
                # This uses the uploaded image as a reference to maintain consistency
                from vertexai.preview.vision_models import Image as VertexImage
                import base64
                
                model = ImageGenerationModel.from_pretrained("imagegeneration@006")
                
                # Decode the base64 image to bytes
                image_bytes_data = base64.b64decode(input_image_base64)
                
                # Create Vertex Image object from bytes
                reference_image = VertexImage(image_bytes=image_bytes_data)
                
                # Generate with reference image
                response = model.edit_image(
                    prompt=prompt_text,
                    base_image=reference_image,
                    number_of_images=1,
                    edit_mode="outpainting",  # or "inpainting-insert" 
                    guidance_scale=15,  # Higher = closer to prompt
                )
                
                if response.images:
                    # Get the first image
                    image = response.images[0]
                    
                    # Convert to bytes
                    import io
                    img_bytes = io.BytesIO()
                    image._pil_image.save(img_bytes, format='PNG')
                    image_data = img_bytes.getvalue()
                    
                    print(f"  ✅ Generated {angle_name} ({len(image_data)} bytes)")
                    return image_data
                else:
                    print(f"  ⚠️  No images returned for {angle_name}")
                    return None
                    
            except Exception as e:
                print(f"  ❌ Error generating {angle_name}: {str(e)}")
                if attempt < self.max_retries - 1:
                    time.sleep(2)
                    continue
                return None
        
        print(f"  ❌ Failed to generate {angle_name} after {self.max_retries} attempts")
        return None
    
    def save_image(self, image_bytes: bytes, filename: str) -> bool:
        """
        Save generated image to disk.
        
        Args:
            image_bytes: PNG image data
            filename: Output filename
            
        Returns:
            True if successful
        """
        try:
            output_path = self.output_dir / filename
            
            # Verify it's a valid image
            img = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGBA if needed (for transparency)
            if img.mode != 'RGBA':
                img = img.convert('RGBA')
            
            # Save as PNG
            img.save(output_path, 'PNG', optimize=True)
            
            print(f"  💾 Saved: {output_path.name} ({img.width}x{img.height})")
            return True
            
        except Exception as e:
            print(f"  ❌ Failed to save {filename}: {str(e)}")
            return False
    
    def generate_all_views(self, input_image: str, clothing_type: str, 
                          clothing_description: str) -> Dict[str, bool]:
        """
        Generate all 7 views of the clothing item.
        
        Args:
            input_image: Path to reference image
            clothing_type: Type of clothing
            clothing_description: Detailed description
            
        Returns:
            Dictionary of angle_name -> success status
        """
        print("\n" + "="*70)
        print("🎨 GENERATING MULTI-VIEW CLOTHING IMAGES")
        print("="*70)
        print(f"📦 Item: {clothing_type}")
        print(f"📝 Description: {clothing_description}")
        print(f"🎯 Target: {len(self.ANGLES)} views")
        print("="*70 + "\n")
        
        # Load reference image
        try:
            image_base64, image_info = self.load_image_as_base64(input_image)
        except Exception as e:
            print(f"❌ Failed to load input image: {str(e)}")
            return {}
        
        results = {}
        successful = 0
        
        # Generate each view
        for angle_name, angle_description in self.ANGLES.items():
            print(f"\n📸 Generating: {angle_name}")
            print(f"   Angle: {angle_description}")
            
            # Create prompt
            prompt = self.create_prompt(angle_description, clothing_type, clothing_description)
            
            # Generate image
            image_bytes = self.generate_view(prompt, image_base64, angle_name)
            
            if image_bytes:
                # Save to disk
                filename = f"{angle_name}.png"
                success = self.save_image(image_bytes, filename)
                results[angle_name] = success
                if success:
                    successful += 1
            else:
                results[angle_name] = False
            
            # Small delay between requests to avoid rate limiting
            time.sleep(1)
        
        # Print summary
        print("\n" + "="*70)
        print("📊 GENERATION SUMMARY")
        print("="*70)
        print(f"✅ Successful: {successful}/{len(self.ANGLES)}")
        print(f"❌ Failed: {len(self.ANGLES) - successful}/{len(self.ANGLES)}")
        print(f"📁 Output directory: {self.output_dir.absolute()}")
        print("="*70 + "\n")
        
        if successful == len(self.ANGLES):
            print("🎉 All 7 background-free clothing views generated successfully!")
            print(f"📂 Files saved at: {self.output_dir.absolute()}")
            print("\n📦 Generated files:")
            for angle_name in self.ANGLES.keys():
                filepath = self.output_dir / f"{angle_name}.png"
                if filepath.exists():
                    print(f"   ✓ {filepath.name}")
        else:
            print("⚠️  Some views failed to generate. Check logs above.")
        
        return results


def main():
    """Main entry point for command-line usage."""
    parser = argparse.ArgumentParser(
        description="Generate 7 consistent views of clothing using Google Gemini 2.5 Flash",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--input_image',
        required=True,
        help='Path to input clothing image'
    )
    
    parser.add_argument(
        '--api_key',
        required=True,
        help='Google Gemini API key'
    )
    
    parser.add_argument(
        '--output_dir',
        default='output/views',
        help='Output directory for generated images (default: output/views)'
    )
    
    parser.add_argument(
        '--clothing_type',
        default='T-Shirt',
        help='Type of clothing (e.g., "T-Shirt", "Hoodie", "Jeans")'
    )
    
    parser.add_argument(
        '--description',
        default='',
        help='Detailed description of the clothing item'
    )
    
    parser.add_argument(
        '--max_retries',
        type=int,
        default=3,
        help='Maximum retry attempts for failed requests (default: 3)'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not os.path.exists(args.input_image):
        print(f"❌ Error: Input image not found: {args.input_image}")
        sys.exit(1)
    
    # Create generator
    generator = ClothingViewGenerator(
        api_key=args.api_key,
        output_dir=args.output_dir,
        max_retries=args.max_retries
    )
    
    # Generate all views
    results = generator.generate_all_views(
        input_image=args.input_image,
        clothing_type=args.clothing_type,
        clothing_description=args.description
    )
    
    # Exit with appropriate code
    if all(results.values()):
        sys.exit(0)
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()

