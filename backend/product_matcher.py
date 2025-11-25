"""
Product Matcher for Outfit Recommendations
Finds actual product images from dataset that match outfit recommendations.
"""

import pandas as pd
from pathlib import Path
import random
from typing import List, Dict, Optional


class ProductMatcher:
    """Matches outfit recommendations to actual products from the dataset."""
    
    def __init__(self, dataset_path="fashion-dataset"):
        self.dataset_path = Path(dataset_path)
        self.styles_csv = self.dataset_path / "styles.csv"
        self.df = None
        self.load_metadata()
    
    def load_metadata(self):
        """Load product metadata from styles.csv."""
        try:
            # Load with error handling for parsing issues
            self.df = pd.read_csv(
                self.styles_csv,
                on_bad_lines='skip',  # Skip problematic lines
                encoding='utf-8',
                low_memory=False
            )
            print(f"✅ Loaded {len(self.df)} products from dataset")
        except Exception as e:
            print(f"⚠️  Error loading metadata: {e}")
            self.df = None
    
    def normalize_color(self, color: str) -> str:
        """Normalize color names for better matching."""
        if not color:
            return ""
        
        color = color.lower().strip()
        
        # Color mappings
        color_map = {
            'denim': 'blue',
            'navy': 'blue',
            'off white': 'white',
            'cream': 'white',
            'beige': 'brown',
            'tan': 'brown',
            'maroon': 'red',
            'burgundy': 'red',
            'olive': 'green',
            'khaki': 'brown',
            'grey': 'gray',
            'silver': 'gray',
            'gold': 'yellow'
        }
        
        return color_map.get(color, color)
    
    def normalize_category(self, category: str) -> str:
        """Normalize category names for better matching."""
        if not category:
            return ""
        
        category = category.lower().strip()
        
        # Category mappings
        category_map = {
            # Tops
            'tshirt': 'tshirts',
            't-shirt': 'tshirts',
            'shirt': 'shirts',
            'top': 'tops',
            'hoodie': 'sweatshirt',
            'sweater': 'sweatshirt',
            'cardigan': 'sweatshirt',
            
            # Bottoms
            'jean': 'jeans',
            'pant': 'trousers',
            'pants': 'trousers',
            'chino': 'chinos',
            'short': 'shorts',
            
            # Shoes
            'shoe': 'shoes',
            'sneaker': 'casual shoes',
            'boot': 'shoes',
            'loafer': 'shoes',
            
            # Accessories
            'watch': 'watches',
            'bag': 'handbags',
            'belt': 'belts'
        }
        
        return category_map.get(category, category)
    
    def find_matching_products(
        self,
        category: str,
        color: Optional[str] = None,
        gender: Optional[str] = None,
        usage: Optional[str] = None,
        max_results: int = 5
    ) -> List[Dict]:
        """
        Find products that match the criteria.
        
        Args:
            category: Article type (e.g., "jeans", "shirt", "sneakers")
            color: Color preference
            gender: "Men", "Women", "Boys", "Girls", "Unisex"
            usage: "Casual", "Formal", "Sports", "Ethnic"
            max_results: Maximum number of products to return
        
        Returns:
            List of matching product dictionaries with id, name, color, image_url
        """
        if self.df is None:
            return []
        
        # Start with full dataset
        filtered = self.df.copy()
        
        # Normalize inputs
        category = self.normalize_category(category)
        if color:
            color = self.normalize_color(color)
        
        # Filter by category
        if category:
            # Try to match articleType
            filtered = filtered[
                filtered['articleType'].str.lower().str.contains(category, na=False, case=False)
            ]
        
        # Filter by color
        if color and len(filtered) > 0:
            filtered = filtered[
                filtered['baseColour'].str.lower().str.contains(color, na=False, case=False)
            ]
        
        # Filter by gender
        if gender and len(filtered) > 0:
            filtered = filtered[
                filtered['gender'].str.lower() == gender.lower()
            ]
        
        # Filter by usage
        if usage and len(filtered) > 0:
            filtered = filtered[
                filtered['usage'].str.lower() == usage.lower()
            ]
        
        # If no results, try relaxed matching (without color)
        if len(filtered) == 0 and color:
            filtered = self.df[
                self.df['articleType'].str.lower().str.contains(category, na=False, case=False)
            ]
        
        # Get random sample
        if len(filtered) > max_results:
            filtered = filtered.sample(max_results)
        
        # Convert to list of dicts
        results = []
        for _, row in filtered.iterrows():
            # Convert any NaN values to safe defaults
            product_id = str(int(row['id'])) if pd.notna(row['id']) else 'unknown'
            results.append({
                'id': product_id,
                'name': str(row.get('productDisplayName', 'Product')) if pd.notna(row.get('productDisplayName')) else 'Product',
                'color': str(row.get('baseColour', 'Unknown')) if pd.notna(row.get('baseColour')) else 'Unknown',
                'category': str(row.get('articleType', category)) if pd.notna(row.get('articleType')) else str(category),
                'gender': str(row.get('gender', 'Unisex')) if pd.notna(row.get('gender')) else 'Unisex',
                'usage': str(row.get('usage', 'Casual')) if pd.notna(row.get('usage')) else 'Casual',
                'image_url': f"/dataset/images/{product_id}.jpg"
            })
        
        return results
    
    def match_outfit_piece(self, piece: Dict) -> Dict:
        """
        Match a single outfit piece to real products.
        
        Args:
            piece: Outfit piece dict from outfit orchestrator
                   {category, color_family, gender, fit_tags, ...}
        
        Returns:
            Updated piece dict with matched_products list
        """
        try:
            category = str(piece.get('category', '')) if piece.get('category') else ''
            color = str(piece.get('color_family', '')) if piece.get('color_family') else ''
            gender = str(piece.get('gender', '')) if piece.get('gender') else None
            
            # Find matching products
            products = self.find_matching_products(
                category=category,
                color=color,
                gender=gender,
                max_results=3  # Get 3 options per piece
            )
            
            # Add to piece
            piece['matched_products'] = products
            piece['has_matches'] = len(products) > 0
        except Exception as e:
            print(f"⚠️  Error matching products for {piece.get('category')}: {e}")
            piece['matched_products'] = []
            piece['has_matches'] = False
        
        return piece
    
    def match_complete_outfit(self, outfit: Dict) -> Dict:
        """
        Match all pieces in an outfit to real products.
        
        Args:
            outfit: Complete outfit dict from outfit orchestrator
        
        Returns:
            Updated outfit with matched_products for each piece
        """
        if 'pieces' in outfit:
            for piece in outfit['pieces']:
                self.match_outfit_piece(piece)
        
        return outfit
    
    def match_all_looks(self, outfit_response: Dict) -> Dict:
        """
        Match all looks in outfit orchestrator response.
        
        Args:
            outfit_response: Full response from outfit orchestrator
        
        Returns:
            Updated response with matched products
        """
        if 'looks' in outfit_response:
            for look in outfit_response['looks']:
                self.match_complete_outfit(look)
        
        return outfit_response


# Global instance
_matcher = None

def get_matcher():
    """Get or create global ProductMatcher instance."""
    global _matcher
    if _matcher is None:
        _matcher = ProductMatcher()
    return _matcher


def match_outfit_recommendations(outfit_data: Dict) -> Dict:
    """
    Convenience function to match outfit recommendations.
    
    Args:
        outfit_data: Outfit orchestrator output
    
    Returns:
        Same data with matched_products added
    """
    matcher = get_matcher()
    return matcher.match_all_looks(outfit_data)


# CLI for testing
if __name__ == "__main__":
    import json
    
    print("\n" + "="*70)
    print("PRODUCT MATCHER TEST")
    print("="*70 + "\n")
    
    matcher = ProductMatcher()
    
    # Test 1: Find blue jeans
    print("Test 1: Find blue jeans for men")
    print("-" * 70)
    products = matcher.find_matching_products(
        category="jeans",
        color="blue",
        gender="Men",
        max_results=3
    )
    
    for i, product in enumerate(products, 1):
        print(f"\n{i}. {product['name']}")
        print(f"   ID: {product['id']}")
        print(f"   Color: {product['color']}")
        print(f"   Category: {product['category']}")
        print(f"   Image: {product['image_url']}")
    
    # Test 2: Find white sneakers
    print("\n\nTest 2: Find white casual shoes")
    print("-" * 70)
    products = matcher.find_matching_products(
        category="sneakers",
        color="white",
        max_results=3
    )
    
    for i, product in enumerate(products, 1):
        print(f"\n{i}. {product['name']}")
        print(f"   ID: {product['id']}")
        print(f"   Color: {product['color']}")
        print(f"   Image: {product['image_url']}")
    
    # Test 3: Match outfit piece
    print("\n\nTest 3: Match outfit piece")
    print("-" * 70)
    test_piece = {
        'category': 'jeans',
        'color_family': 'blue',
        'gender': 'Men',
        'fit_tags': ['slim', 'tapered']
    }
    
    matched = matcher.match_outfit_piece(test_piece)
    print(f"Original piece: {test_piece['category']} - {test_piece['color_family']}")
    print(f"Found {len(matched['matched_products'])} matching products")
    
    for product in matched['matched_products']:
        print(f"  • {product['name']}")
    
    print("\n" + "="*70 + "\n")

