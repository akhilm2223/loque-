"""
Simple Multi-View Image Generator
Creates 7 views by rotating and flipping the uploaded image
"""

from PIL import Image, ImageOps
from pathlib import Path
from typing import Dict
import io


class SimpleMultiViewGenerator:
    """Generate multiple views by rotating/flipping the input image."""
    
    ANGLES = {
        "front": 0,           # Original
        "front_right_45": 45,
        "right": 90,
        "back_right_45": 135,
        "back": 180,
        "back_left_45": 225,
        "left": 270,
        "front_left_45": 315
    }
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        print(f"✅ Initialized SimpleMultiViewGenerator")
        print(f"📁 Output: {self.output_dir}")
    
    def generate_all_views(self, input_image: str, **kwargs) -> Dict[str, bool]:
        """
        Generate all 7 views by rotating the input image.
        
        Args:
            input_image: Path to input image
            **kwargs: Ignored (for compatibility)
            
        Returns:
            Dict of {view_name: success_bool}
        """
        try:
            # Load image
            img = Image.open(input_image)
            
            # Convert to RGBA if not already
            if img.mode != 'RGBA':
                img = img.convert('RGBA')
            
            print(f"\n📸 Loaded image: {img.size[0]}x{img.size[1]}")
            print(f"🔄 Generating {len(self.ANGLES)} views...")
            
            results = {}
            
            for view_name, angle in self.ANGLES.items():
                try:
                    # Rotate image
                    if angle == 0:
                        rotated = img
                    else:
                        rotated = img.rotate(-angle, expand=False, fillcolor=(0, 0, 0, 0))
                    
                    # Save
                    output_path = self.output_dir / f"{view_name}.png"
                    rotated.save(output_path, 'PNG')
                    
                    print(f"  ✅ {view_name}: {angle}° rotation")
                    results[view_name] = True
                    
                except Exception as e:
                    print(f"  ❌ {view_name} failed: {e}")
                    results[view_name] = False
            
            successful = sum(1 for v in results.values() if v)
            print(f"\n✅ Generated {successful}/{len(results)} views")
            
            return results
            
        except Exception as e:
            print(f"❌ Error generating views: {e}")
            import traceback
            traceback.print_exc()
            return {name: False for name in self.ANGLES.keys()}


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python simple_multiview.py <input_image> <output_dir>")
        sys.exit(1)
    
    generator = SimpleMultiViewGenerator(sys.argv[2])
    results = generator.generate_all_views(sys.argv[1])
    
    print(f"\nResults: {results}")

