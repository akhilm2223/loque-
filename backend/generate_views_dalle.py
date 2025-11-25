"""
Generate 7 clothing views using OpenAI DALL-E 3
Much simpler and works immediately!
"""

import os
import base64
import time
from pathlib import Path
from typing import Dict, Optional
from openai import OpenAI
from PIL import Image
import io


class DalleViewGenerator:
    """Generate 7 views of clothing using DALL-E 3"""
    
    ANGLES = {
        "front_left_45": "front-left 45-degree angle view",
        "left": "direct left side profile view",
        "back_left_45": "back-left 45-degree angle view",
        "back": "direct back view",
        "back_right_45": "back-right 45-degree angle view",
        "right": "direct right side profile view",
        "front_right_45": "front-right 45-degree angle view"
    }
    
    def __init__(self, output_dir: str):
        """Initialize with OpenAI API key from environment"""
        from dotenv import load_dotenv
        load_dotenv()
        
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key or api_key.startswith('sk-your'):
            raise ValueError("Valid OPENAI_API_KEY required in .env file")
        
        self.client = OpenAI(api_key=api_key)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"[OK] Initialized DALL-E Generator")
        print(f"   Output: {self.output_dir.absolute()}")
    
    def create_prompt(self, angle_desc: str, clothing_type: str, description: str) -> str:
        """Create DALL-E prompt"""
        return f"""Professional product photography of a {description} {clothing_type}.

View: {angle_desc}
Style: Clean product photo on pure white background
Lighting: Soft, even studio lighting
Quality: High-resolution, sharp focus
Details: Show fabric texture clearly
No models, no shadows, no text

Generate ONLY the clothing item from this specific angle."""
    
    def generate_view(self, angle_name: str, clothing_type: str, description: str) -> Optional[bytes]:
        """Generate one view using DALL-E 3"""
        try:
            angle_desc = self.ANGLES[angle_name]
            prompt = self.create_prompt(angle_desc, clothing_type, description)
            
            print(f"   Generating {angle_name}...")
            
            response = self.client.images.generate(
                model="dall-e-3",
                prompt=prompt,
                size="1024x1024",
                quality="standard",
                n=1
            )
            
            # Download image
            image_url = response.data[0].url
            import requests
            img_response = requests.get(image_url)
            
            if img_response.status_code == 200:
                print(f"   [OK] Generated {angle_name}")
                return img_response.content
            else:
                print(f"   [ERROR] Failed to download {angle_name}")
                return None
                
        except Exception as e:
            print(f"   [ERROR] {angle_name}: {str(e)}")
            return None
    
    def save_image(self, image_bytes: bytes, filename: str) -> bool:
        """Save PNG image"""
        try:
            output_path = self.output_dir / filename
            
            # Verify it's valid
            img = Image.open(io.BytesIO(image_bytes))
            
            # Convert to RGBA (transparent background)
            if img.mode != 'RGBA':
                img = img.convert('RGBA')
            
            # Save
            img.save(output_path, 'PNG', optimize=True)
            
            print(f"   [SAVED] {filename}")
            return True
            
        except Exception as e:
            print(f"   [ERROR] Save failed: {str(e)}")
            return False
    
    def generate_all_views(self, clothing_type: str, description: str) -> Dict[str, bool]:
        """Generate all 7 views"""
        print("\n" + "="*70)
        print("GENERATING 7 CLOTHING VIEWS WITH DALL-E 3")
        print("="*70)
        print(f"Item: {clothing_type}")
        print(f"Description: {description}")
        print("="*70 + "\n")
        
        results = {}
        successful = 0
        
        for angle_name in self.ANGLES.keys():
            # Generate
            image_bytes = self.generate_view(angle_name, clothing_type, description)
            
            if image_bytes:
                # Save
                filename = f"{angle_name}.png"
                success = self.save_image(image_bytes, filename)
                results[angle_name] = success
                if success:
                    successful += 1
            else:
                results[angle_name] = False
            
            # Small delay to avoid rate limits
            time.sleep(1)
        
        # Summary
        print("\n" + "="*70)
        print(f"SUMMARY: {successful}/7 successful")
        print(f"Output: {self.output_dir.absolute()}")
        print("="*70 + "\n")
        
        return results


def main():
    """Test the generator"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate 7 views with DALL-E 3")
    parser.add_argument('--output_dir', required=True, help='Output directory')
    parser.add_argument('--clothing_type', required=True, help='Type of clothing')
    parser.add_argument('--description', required=True, help='Description')
    
    args = parser.parse_args()
    
    generator = DalleViewGenerator(output_dir=args.output_dir)
    results = generator.generate_all_views(
        clothing_type=args.clothing_type,
        description=args.description
    )
    
    if all(results.values()):
        print("[SUCCESS] All 7 views generated!")
        exit(0)
    else:
        print("[PARTIAL] Some views failed")
        exit(1)


if __name__ == "__main__":
    main()

