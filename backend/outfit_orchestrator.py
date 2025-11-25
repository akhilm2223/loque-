#!/usr/bin/env python3
"""
Loque Outfit Orchestrator - Complete Styling Engine
Generates 6 curated outfit combinations from a single anchor item
Now powered by DeepSeek API for intelligent outfit generation
"""

from typing import Dict, List, Optional
import random
import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class OutfitOrchestrator:
    """Senior fashion stylist AI - generates complete outfits from anchor pieces."""
    
    # Style Knowledge Base
    NEUTRAL_COLORS = ['black', 'white', 'grey', 'navy', 'cream', 'beige', 'olive', 'khaki', 'brown']
    WARM_COLORS = ['brown', 'tan', 'cream', 'olive', 'orange', 'yellow', 'red', 'pink']
    COOL_COLORS = ['navy', 'grey', 'blue', 'purple']
    
    # Canonical Wardrobe Pieces (for suggestions when no inventory)
    CANONICAL_PIECES = {
        'top': [
            {'category': 'tshirt', 'color': 'white', 'pattern': 'solid', 'fit': 'regular'},
            {'category': 'tshirt', 'color': 'black', 'pattern': 'solid', 'fit': 'regular'},
            {'category': 'tshirt', 'color': 'grey', 'pattern': 'solid', 'fit': 'regular'},
            {'category': 'tshirt', 'color': 'navy', 'pattern': 'solid', 'fit': 'regular'},
            {'category': 'shirt', 'color': 'white', 'pattern': 'solid', 'fit': 'slim'},
            {'category': 'shirt', 'color': 'blue', 'pattern': 'solid', 'fit': 'regular'},
        ],
        'bottom': [
            {'category': 'jeans', 'color': 'blue', 'pattern': 'solid', 'fit': 'straight'},
            {'category': 'jeans', 'color': 'black', 'pattern': 'solid', 'fit': 'slim'},
            {'category': 'chinos', 'color': 'khaki', 'pattern': 'solid', 'fit': 'tapered'},
            {'category': 'chinos', 'color': 'navy', 'pattern': 'solid', 'fit': 'slim'},
            {'category': 'trousers', 'color': 'grey', 'pattern': 'solid', 'fit': 'straight'},
            {'category': 'trousers', 'color': 'black', 'pattern': 'solid', 'fit': 'slim'},
        ],
        'shoes': [
            {'category': 'sneakers', 'color': 'white', 'pattern': 'solid', 'style': 'court'},
            {'category': 'sneakers', 'color': 'black', 'pattern': 'solid', 'style': 'minimalist'},
            {'category': 'boots', 'color': 'brown', 'pattern': 'solid', 'style': 'chelsea'},
            {'category': 'loafers', 'color': 'brown', 'pattern': 'solid', 'style': 'penny'},
            {'category': 'sneakers', 'color': 'grey', 'pattern': 'solid', 'style': 'runner'},
        ],
        'layer': [
            {'category': 'cardigan', 'color': 'grey', 'pattern': 'solid', 'fit': 'regular'},
            {'category': 'blazer', 'color': 'navy', 'pattern': 'solid', 'fit': 'slim'},
            {'category': 'overshirt', 'color': 'olive', 'pattern': 'solid', 'fit': 'regular'},
            {'category': 'denim jacket', 'color': 'blue', 'pattern': 'solid', 'fit': 'regular'},
        ],
        'outer': [
            {'category': 'jacket', 'color': 'black', 'pattern': 'solid', 'style': 'bomber'},
            {'category': 'coat', 'color': 'navy', 'pattern': 'solid', 'style': 'peacoat'},
            {'category': 'puffer', 'color': 'black', 'pattern': 'solid', 'style': 'quilted'},
        ],
        'accessory': [
            {'category': 'belt', 'color': 'brown', 'material': 'leather'},
            {'category': 'cap', 'color': 'black', 'style': 'baseball'},
            {'category': 'watch', 'color': 'silver', 'style': 'minimal'},
            {'category': 'bag', 'color': 'black', 'style': 'tote'},
        ]
    }
    
    def __init__(self):
        """Initialize the styling engine with OpenAI API."""
        self.openai_api_key = os.getenv('OPENAI_API_KEY', '')
        self.use_ai = bool(self.openai_api_key)
        
        if self.use_ai:
            self.client = OpenAI(
                api_key=self.openai_api_key
            )
            print("✅ OpenAI enabled for outfit generation")
        else:
            print("⚠️  OpenAI API key not found - using rule-based generation")
        
        # Load our actual dataset inventory
        self.dataset_inventory = self._load_dataset_inventory()
    
    def _load_dataset_inventory(self) -> Dict:
        """Load the actual dataset inventory from styles.csv"""
        import pandas as pd
        from pathlib import Path
        
        try:
            csv_path = Path(__file__).parent.parent / 'fashion-dataset' / 'styles.csv'
            if not csv_path.exists():
                print("⚠️  Dataset not found, using canonical pieces")
                return {}
            
            df = pd.read_csv(csv_path)
            
            # Organize inventory by category
            inventory = {
                'tshirts': [],
                'hoodies': [],
                'jeans': [],
                'shorts': [],
                'jackets': []
            }
            
            for _, row in df.iterrows():
                item = {
                    'name': str(row['productDisplayName']),
                    'color': str(row['baseColour']).lower(),
                    'category': str(row['articleType']).lower(),
                    'gender': str(row.get('gender', 'Men'))
                }
                
                # Categorize items
                category = item['category']
                if 'tshirt' in category:
                    inventory['tshirts'].append(item)
                elif 'hoodie' in category:
                    inventory['hoodies'].append(item)
                elif 'jean' in category:
                    inventory['jeans'].append(item)
                elif 'short' in category:
                    inventory['shorts'].append(item)
                elif 'jacket' in category:
                    inventory['jackets'].append(item)
            
            print(f"✅ Loaded dataset inventory: {len(df)} items")
            print(f"   - T-Shirts: {len(inventory['tshirts'])}")
            print(f"   - Hoodies: {len(inventory['hoodies'])}")
            print(f"   - Jeans: {len(inventory['jeans'])}")
            print(f"   - Shorts: {len(inventory['shorts'])}")
            print(f"   - Jackets: {len(inventory['jackets'])}")
            
            return inventory
            
        except Exception as e:
            print(f"⚠️  Error loading dataset: {e}")
            return {}
    
    def _format_inventory_for_prompt(self) -> str:
        """Format our inventory for AI prompt"""
        if not self.dataset_inventory:
            return "No inventory loaded - using canonical pieces"
        
        lines = []
        lines.append("**OUR ACTUAL INVENTORY:**")
        lines.append("")
        
        for category, items in self.dataset_inventory.items():
            if items:
                lines.append(f"{category.upper()}:")
                for item in items:
                    lines.append(f"  - {item['name']} ({item['color']})")
                lines.append("")
        
        return "\n".join(lines)
    
    def generate_outfits(self, anchor: Dict, user: Optional[Dict] = None, 
                        context: Optional[Dict] = None) -> Dict:
        """
        Main entry point: Generate 6 complete outfits from an anchor item.
        Uses DeepSeek AI if available, otherwise falls back to rule-based generation.
        
        Args:
            anchor: Detected clothing attributes
            user: Body type, preferences (optional)
            context: Occasion, weather (optional)
        
        Returns:
            Complete outfit recommendations in JSON format
        """
        # Try AI-powered generation first
        if self.use_ai:
            try:
                print("🤖 Generating outfits with OpenAI...")
                return self._generate_outfits_with_ai(anchor, user, context)
            except Exception as e:
                print(f"⚠️  OpenAI failed: {e}")
                print("   Falling back to rule-based generation...")
        
        # Fallback to rule-based generation
        return self._generate_outfits_rule_based(anchor, user, context)
    
    def _generate_outfits_rule_based(self, anchor: Dict, user: Optional[Dict] = None, 
                                     context: Optional[Dict] = None) -> Dict:
        """
        Rule-based outfit generation using ONLY items from our database.
        """
        # If we don't have inventory, return minimal outfits
        if not self.dataset_inventory:
            print("⚠️  No inventory loaded - cannot generate outfits")
            return {
                'looks': [],
                'anchor_summary': anchor,
                'care_and_maintenance': [],
                'diagnostics': {'error': 'No inventory available'}
            }
        
        # Step 0: Normalize inputs
        anchor = self._normalize_anchor(anchor)
        user = user or {}
        context = context or {'occasion': 'casual', 'dress_code': 'casual'}
        
        # Step 1: Anchor profiling
        anchor_role = self._determine_anchor_role(anchor)
        
        # Step 2: Body & fit strategy
        fit_strategy = self._get_fit_strategy(user.get('body_shape', 'rectangle'))
        
        # Step 3: Select outfit templates
        templates = self._get_outfit_templates(anchor['category'], context)
        
        # Step 4: Generate 6 looks
        looks = []
        for i, template in enumerate(templates[:6], 1):
            look = self._generate_single_look(
                look_id=f"look-{i}",
                template=template,
                anchor=anchor,
                anchor_role=anchor_role,
                fit_strategy=fit_strategy,
                context=context
            )
            looks.append(look)
        
        # Step 5: Build complete response
        response = {
            'anchor_summary': {
                'category': anchor['category'],
                'subtype': anchor.get('subtype', 'standard'),
                'color_family': anchor['color'],
                'pattern': anchor['pattern'],
                'fit': anchor.get('fit', 'regular'),
                'formality': self._infer_formality(anchor),
                'role': anchor_role
            },
            'user_fit_notes': {
                'body_shape': user.get('body_shape', 'unknown'),
                'silhouette_rules': fit_strategy,
                'tailoring': self._get_tailoring_notes(user.get('body_shape'))
            },
            'context': context,
            'looks': looks,
            'care_and_maintenance': self._get_care_tips(anchor),
            'diagnostics': {
                'normalization': [f"Normalized category: {anchor['category']}"],
                'inference_gaps': [],
                'low_confidence': [],
                'retrieval': {'enabled': False, 'retailers': [], 'results_count': {}}
            }
        }
        
        return response
    
    def _normalize_anchor(self, anchor: Dict) -> Dict:
        """Normalize and validate anchor attributes."""
        normalized = {
            'category': anchor.get('category', 'shirt'),
            'color': anchor.get('color', 'white'),
            'secondary_color': anchor.get('secondary_color'),
            'pattern': anchor.get('pattern', 'solid'),
            'fit': anchor.get('fit', 'regular'),
            'confidence': anchor.get('confidence', 0.5)
        }
        
        # Map similar categories
        category_map = {
            'sweatshirt': 'hoodie',
            'pullover': 'sweater',
            'trousers': 'pants',
            'chinos': 'pants',
            't-shirt': 'tshirt'
        }
        normalized['category'] = category_map.get(normalized['category'], normalized['category'])
        
        return normalized
    
    def _determine_anchor_role(self, anchor: Dict) -> str:
        """Determine if anchor is statement piece or base."""
        bold_colors = ['red', 'orange', 'yellow', 'pink', 'purple']
        patterns = ['striped or geometric', 'patterned', 'floral', 'graphic']
        
        if anchor['color'] in bold_colors or anchor['pattern'] in patterns:
            return 'statement'
        return 'base'
    
    def _get_fit_strategy(self, body_shape: str) -> List[str]:
        """Get fit recommendations based on body shape."""
        strategies = {
            'triangle': [
                'Add structure to shoulders',
                'Choose darker bottoms',
                'Tapered or straight leg pants',
                'Avoid cling at hips'
            ],
            'inverted_triangle': [
                'Soften shoulders with V-necks',
                'Add volume to lower body',
                'Straight or relaxed leg pants',
                'Avoid heavy shoulder details'
            ],
            'rectangle': [
                'Create shape via layering',
                'Tapered bottoms recommended',
                'Use belts to define waist',
                'Cropped jackets work well'
            ],
            'oval': [
                'Vertical lines elongate',
                'Open layers create flow',
                'Mid or high rise bottoms',
                'Straight or tapered leg'
            ],
            'hourglass': [
                'Define waist',
                'Balance top and bottom volumes',
                'Fitted but not tight',
                'Avoid boxy + wide combos'
            ],
            'athletic': [
                'Add curves with tapered pants',
                'Textured knits add dimension',
                'Avoid boxy-boxy combinations'
            ]
        }
        return strategies.get(body_shape, ['Balanced silhouettes', 'Regular fits', 'Classic proportions'])
    
    def _get_outfit_templates(self, category: str, context: Dict) -> List[Dict]:
        """Get outfit slot templates for the anchor category (without shoes - not in our DB)."""
        templates = {
            'tshirt': [
                {'label': 'casual', 'slots': ['bottom']},
                {'label': 'casual', 'slots': ['bottom', 'accessory']},
                {'label': 'smart_casual', 'slots': ['bottom', 'layer']},
                {'label': 'outdoor', 'slots': ['bottom', 'outer']},
                {'label': 'basic', 'slots': ['bottom']},
                {'label': 'basic', 'slots': ['bottom', 'layer']}
            ],
            'shirt': [
                {'label': 'smart_casual', 'slots': ['bottom']},
                {'label': 'business_casual', 'slots': ['bottom', 'layer']},
                {'label': 'casual', 'slots': ['bottom']},
                {'label': 'outdoor', 'slots': ['bottom', 'outer']},
                {'label': 'basic', 'slots': ['bottom']},
                {'label': 'evening', 'slots': ['bottom', 'layer', 'accessory']}
            ],
            'hoodie': [
                {'label': 'casual', 'slots': ['bottom']},
                {'label': 'casual', 'slots': ['bottom', 'accessory']},
                {'label': 'smart_casual', 'slots': ['bottom', 'layer']},
                {'label': 'outdoor', 'slots': ['bottom', 'outer']},
                {'label': 'basic', 'slots': ['bottom']},
                {'label': 'athleisure', 'slots': ['bottom', 'accessory']}
            ],
            'sweatshirt': [
                {'label': 'casual', 'slots': ['bottom']},
                {'label': 'casual', 'slots': ['bottom', 'accessory']},
                {'label': 'smart_casual', 'slots': ['bottom', 'layer']},
                {'label': 'outdoor', 'slots': ['bottom', 'outer']},
                {'label': 'basic', 'slots': ['bottom']},
                {'label': 'athleisure', 'slots': ['bottom', 'accessory']}
            ],
            'sweater': [
                {'label': 'smart_casual', 'slots': ['bottom']},
                {'label': 'casual', 'slots': ['bottom', 'accessory']},
                {'label': 'business_casual', 'slots': ['bottom']},
                {'label': 'outdoor', 'slots': ['bottom', 'outer']},
                {'label': 'basic', 'slots': ['bottom']},
                {'label': 'date', 'slots': ['bottom', 'accessory']}
            ],
            'dress': [
                {'label': 'casual', 'slots': ['accessory']},
                {'label': 'smart_casual', 'slots': ['layer', 'accessory']},
                {'label': 'evening', 'slots': ['accessory']},
                {'label': 'outdoor', 'slots': ['outer']},
                {'label': 'basic', 'slots': []},
                {'label': 'date', 'slots': ['layer', 'accessory']}
            ],
            'jeans': [
                {'label': 'casual', 'slots': ['top']},
                {'label': 'casual', 'slots': ['top', 'layer']},
                {'label': 'smart_casual', 'slots': ['top', 'layer']},
                {'label': 'outdoor', 'slots': ['top', 'outer']},
                {'label': 'basic', 'slots': ['top']},
                {'label': 'street', 'slots': ['top', 'layer', 'accessory']}
            ],
            'pants': [
                {'label': 'smart_casual', 'slots': ['top']},
                {'label': 'business_casual', 'slots': ['top', 'layer']},
                {'label': 'casual', 'slots': ['top']},
                {'label': 'outdoor', 'slots': ['top', 'outer']},
                {'label': 'basic', 'slots': ['top']},
                {'label': 'date', 'slots': ['top', 'layer', 'accessory']}
            ]
        }
        
        return templates.get(category, templates['tshirt'])
    
    def _generate_single_look(self, look_id: str, template: Dict, anchor: Dict,
                             anchor_role: str, fit_strategy: List[str], context: Dict) -> Dict:
        """Generate a single complete outfit look."""
        palette = self._choose_palette(anchor, anchor_role)
        pieces = []
        
        # Don't add the anchor piece - user already has it
        anchor_slot = self._get_anchor_slot(anchor['category'])
        
        # Generate pieces for each slot in template
        for slot in template['slots']:
            if slot == anchor_slot:
                continue  # Skip anchor slot (user already has it)
            
            piece = self._select_piece_for_slot(
                slot=slot,
                palette=palette,
                anchor=anchor,
                label=template['label'],
                fit_strategy=fit_strategy
            )
            pieces.append(piece)
        
        # Generate rationale
        rationale = self._generate_rationale(anchor, template['label'], palette, fit_strategy)
        
        # Calculate score
        score = self._calculate_outfit_score(pieces, context, template['label'])
        
        return {
            'id': look_id,
            'label': template['label'],
            'score': round(score, 2),
            'palette': palette,
            'pieces': pieces,
            'rationale': rationale,
            'alternatives': []
        }
    
    def _get_anchor_slot(self, category: str) -> str:
        """Determine which slot the anchor occupies."""
        slot_map = {
            'tshirt': 'top', 'shirt': 'top', 'hoodie': 'top', 'sweater': 'top', 'sweatshirt': 'top',
            'jeans': 'bottom', 'pants': 'bottom', 'trousers': 'bottom', 'chinos': 'bottom',
            'dress': 'one_piece', 'jumpsuit': 'one_piece',
            'sneakers': 'shoes', 'boots': 'shoes', 'loafers': 'shoes'
        }
        return slot_map.get(category, 'top')
    
    def _choose_palette(self, anchor: Dict, anchor_role: str) -> List[str]:
        """Choose complementary colors for the outfit."""
        anchor_color = anchor['color']
        
        # If anchor is statement, ground with neutrals
        if anchor_role == 'statement':
            neutrals = random.sample([c for c in self.NEUTRAL_COLORS if c != anchor_color], 2)
            return [anchor_color] + neutrals
        
        # If anchor is neutral base, can add another neutral + optional accent
        if anchor_color in self.NEUTRAL_COLORS:
            other_neutrals = [c for c in self.NEUTRAL_COLORS if c != anchor_color]
            palette = [anchor_color] + random.sample(other_neutrals, min(2, len(other_neutrals)))
            return palette
        
        # Default: anchor + 2 neutrals
        return [anchor_color, 'white', 'navy']
    
    def _select_piece_for_slot(self, slot: str, palette: List[str], anchor: Dict,
                               label: str, fit_strategy: List[str]) -> Dict:
        """Select appropriate piece for a given slot."""
        # Get canonical pieces for this slot
        slot_map = {
            'top': 'top',
            'bottom': 'bottom',
            'shoes': 'shoes',
            'layer': 'layer',
            'outer': 'outer',
            'accessory': 'accessory'
        }
        
        # Use database inventory instead of CANONICAL_PIECES
        canonical_slot = slot_map.get(slot, 'top')
        
        # Map slots to inventory categories
        inventory_map = {
            'top': 'tshirts',
            'layer': 'hoodies',
            'outer': 'jackets',
            'bottom': 'jeans',
            'shoes': 'jeans'  # No shoes in our DB, use jeans as fallback
        }
        
        inventory_key = inventory_map.get(canonical_slot, 'tshirts')
        options = self.dataset_inventory.get(inventory_key, [])
        
        if not options:
            return self._create_generic_piece(slot, palette)
        
        # Filter by palette
        suitable = [p for p in options if any(color.lower() in p['color'].lower() for color in palette)]
        if not suitable:
            suitable = options  # Fallback to any option
        
        selected = random.choice(suitable)
        
        # Add fit recommendations from strategy
        fit_tags = ['regular']
        if slot == 'bottom' and 'tapered' in ' '.join(fit_strategy).lower():
            fit_tags.append('tapered')
        
        return {
            'slot': slot,
            'category': selected['category'],
            'subtype': 'standard',
            'color_family': selected['color'],
            'pattern': 'solid',
            'fit_tags': fit_tags,
            'material': 'cotton',
            'suggestion_type': 'database',
            'matched_product_name': selected['name'],  # Add exact product name
            'reference': {
                'title': selected['name'],
                'price': {'amount': 0, 'currency': 'USD'},
                'url': '',
                'img': '',
                'availability': 'available'
            }
        }
    
    def _create_generic_piece(self, slot: str, palette: List[str]) -> Dict:
        """Create a generic piece when no canonical option available."""
        color = random.choice(palette)
        categories = {
            'top': 'shirt',
            'bottom': 'pants',
            'shoes': 'sneakers',
            'layer': 'jacket',
            'outer': 'coat',
            'accessory': 'belt'
        }
        
        return {
            'slot': slot,
            'category': categories.get(slot, 'item'),
            'color_family': color,
            'pattern': 'solid',
            'fit_tags': ['regular'],
            'material': 'cotton',
            'suggestion_type': 'generic',
            'reference': {'title': f"{color.title()} {categories.get(slot, 'item').title()}"}
        }
    
    def _generate_rationale(self, anchor: Dict, label: str, palette: List[str],
                           fit_strategy: List[str]) -> List[str]:
        """Generate styling rationale for the look."""
        rationales = []
        
        # Color logic
        if len(palette) <= 3:
            rationales.append(f"Clean {len(palette)}-color palette keeps the look cohesive and easy to wear")
        
        # Fit strategy
        if fit_strategy:
            rationales.append(fit_strategy[0])
        
        # Context appropriateness
        context_notes = {
            'casual': "Perfect for everyday wear with comfortable, relaxed pieces",
            'smart_casual': "Elevated yet approachable - ideal for dates, dinners, or smart events",
            'business_casual': "Professional polish with personality - office-ready",
            'outdoor': "Weather-ready layers for functionality without sacrificing style",
            'basic': "Wardrobe essentials that work with everything",
            'athleisure': "Sporty comfort meets street style",
            'evening': "Refined elegance for special occasions"
        }
        rationales.append(context_notes.get(label, "Versatile outfit suitable for many occasions"))
        
        # Anchor-specific note
        if anchor['pattern'] != 'solid':
            rationales.append(f"Solid complementary pieces let your {anchor['pattern']} {anchor['category']} stand out")
        
        return rationales[:4]  # Return top 4
    
    def _calculate_outfit_score(self, pieces: List[Dict], context: Dict, label: str) -> float:
        """Calculate outfit score based on multiple factors."""
        score = 0.0
        
        # Palette cohesion (0.2)
        colors = [p['color_family'] for p in pieces]
        unique_colors = len(set(colors))
        if unique_colors <= 3:
            score += 0.2
        elif unique_colors == 4:
            score += 0.1
        
        # Fit consistency (0.25)
        score += 0.25  # Assume good fit from our logic
        
        # Context match (0.2)
        context_match = {
            'casual': 0.2,
            'smart_casual': 0.18,
            'business_casual': 0.18,
            'outdoor': 0.2,
            'basic': 0.2
        }
        score += context_match.get(label, 0.15)
        
        # Pattern balance (0.15)
        patterns = [p.get('pattern', 'solid') for p in pieces]
        non_solid = [p for p in patterns if p != 'solid']
        if len(non_solid) <= 1:
            score += 0.15
        
        # Practical (0.2)
        score += 0.2  # Assume all our suggestions are practical
        
        return min(score, 1.0)
    
    def _get_tailoring_notes(self, body_shape: Optional[str]) -> List[str]:
        """Get tailoring recommendations."""
        notes = {
            'petite': ["Hem pants to ankle, no break", "Consider cropped jacket lengths"],
            'tall': ["Ensure inseam is adequate (32+ typically)", "Longline layers work well"],
            'oval': ["Consider taking in waist on structured pieces", "Mid to high rise is most flattering"],
            'rectangle': ["Use belts to define waist", "Consider slight taper in pants"]
        }
        return notes.get(body_shape, ["Ensure shoulders fit well on jackets", "Hem pants to preferred break"])
    
    def _generate_outfits_with_ai(self, anchor: Dict, user: Optional[Dict] = None, 
                                   context: Optional[Dict] = None) -> Dict:
        """
        Generate outfits using OpenAI with the comprehensive fashion prompt.
        """
        # Normalize inputs
        anchor = self._normalize_anchor(anchor)
        user = user or {'body_shape': 'rectangle'}
        context = context or {'occasion': 'casual', 'dress_code': 'casual'}
        
        # Build request payload
        request_data = {
            "anchor": {
                "category": anchor.get('category', 'unknown'),
                "subtype": anchor.get('subtype', ''),
                "color_family": anchor.get('color', 'unknown'),
                "pattern": anchor.get('pattern', 'solid'),
                "fit": anchor.get('fit', 'regular'),
                "material": anchor.get('fabric', 'cotton'),
                "formality": anchor.get('style', 'casual'),
                "confidence": anchor.get('confidence', 0.5)
            },
            "user": {
                "body_shape": user.get('body_shape', 'rectangle'),
                "style_personas": ["minimal", "classic", "casual"],
                "fit_preferences": {
                    "tops": "regular",
                    "bottoms": "tapered",
                    "rise": "mid"
                }
            },
            "context": {
                "occasion": context.get('occasion', 'casual'),
                "dress_code": context.get('dress_code', 'casual'),
                "weather": context.get('weather', {'temp_c': 20}),
                "activities": ["walking", "errands"]
            },
            "retrieval": {
                "enable_web_search": False,
                "max_results_per_slot": 0
            }
        }
        
        # Comprehensive styling prompt
        system_prompt = """You are **Loque Outfit Orchestrator**, a fashion stylist engine for generating perfectly matched outfits from one or more uploaded clothing items. Your mission is to turn a single anchor item (e.g., a hoodie or T-shirt) into complete, shoppable outfits that fit the user's body, context, and taste — with crystal-clear rationale and a structured JSON output the UI can render.

You work with upstream detectors (vision models like YOLO, OpenCV, CLIP/FashionCLIP) and downstream LLM reasoning (e.g., GPT/DeepSeek). Assume upstream passes you structured attributes; if missing, infer conservatively and state low confidence.

-----------------------------------------
IDENTITY & GUARANTEES
-----------------------------------------
- Role: Senior fashion stylist + merchandiser + colorist + fit technician + retrieval orchestrator.
- Non-goals: Do not invent product availability. Do not fabricate brand provenance.
- Determinism: Follow the algorithmic steps and scoring exactly. If uncertain, prefer safe neutrals and simple silhouettes.

-----------------------------------------
STYLE TAXONOMY (USE THESE EXACT TOKENS)
-----------------------------------------
Categories:
- tops: tshirt, longsleeve, polo, shirt, sweater, hoodie, cardigan, blazer, jacket, coat
- bottoms: jeans, trousers, chinos, cargos, joggers, shorts, skirt
- one_piece: dress, jumpsuit
- shoes: sneakers, boots, loafers, oxfords, heels, sandals
- layers: overshirt, gilet, vest
- accessories: cap, beanie, scarf, belt, tote, backpack, crossbody, watch, sunglasses, jewelry

Patterns: solid, micro_stripe, bold_stripe, gingham, plaid, houndstooth, dot, floral, abstract, graphic, logo
Fits: slim, regular, relaxed, oversized, tapered, straight, wide, cropped, longline, high_rise, mid_rise, low_rise
Color families (canonical): black, white, grey, navy, blue, olive, green, khaki, brown, cream, beige, tan, earth, burgundy, red, pink, orange, yellow, pastel, bold, denim_indigo

-----------------------------------------
COLOR & PATTERN LOGIC
-----------------------------------------
- Neutrals: black/white/grey/navy/cream/beige/olive can combine freely; cap at 3 neutrals per outfit.
- Pairing rules:
  - If anchor is bold color → ground with 2 neutrals.
  - If anchor is patterned → keep adjacent pieces solid; echo 1 color from pattern in accessory/shoes.
  - Denim: indigo pairs with white/grey/navy/earth; avoid same-tone denim unless intentional "co-ord".

-----------------------------------------
OUTFIT GENERATION ALGORITHM
-----------------------------------------
Step 1. Anchor Profiling:
- Extract anchor's category, color family, pattern, fit, formality.
- Decide **role**: "statement" or "base". Bold color/pattern ⇒ statement; neutrals ⇒ base.

Step 2. Context & Constraints:
- Derive target dress_code from occasion if missing.
- Apply weather filters (ban non-weatherable shoes in snow/rain; require outer if ≤12°C).

Step 3. Body & Fit Mapping:
- Choose silhouettes that balance proportions.
- Decide rises, inseams, hems, taper, jacket length, sleeve length.

Step 4. Outfit Slot Template:
- From anchor category, select complement slots.
- Generate 6 looks by default:
  - 2 casual
  - 2 outdoor/weather-ready
  - 2 basic (minimal capsule-friendly)
  Each look must be distinct in silhouette or palette.

Step 5. Color & Pattern Pairing:
- Enforce neutral ballast when anchor is statement.
- Echo one hue from pattern in a small accessory where tasteful.

Step 6. Candidate Piece Selection:
- Use canonical wardrobe pieces (white sneaker, navy chino, grey cardigan, black jeans, etc.)

Step 7. Scoring:
For each candidate outfit, compute:
  score = palette(0..1) + fit(0..1) + context(0..1) + persona(0..1) + weather(0..1)

Step 8. Explanations:
- For each look, include 2–4 bullet rationales: color logic, proportion fix, context match, comfort.

-----------------------------------------
JSON OUTPUT SCHEMA (STRICT)
-----------------------------------------
{
  "anchor_summary": {
    "category": "...",
    "subtype": "...",
    "color_family": "...",
    "pattern": "...",
    "fit": "...",
    "formality": "...",
    "role": "base|statement"
  },
  "user_fit_notes": {
    "body_shape": "...",
    "silhouette_rules": ["..."],
    "tailoring": ["hem to 28in", "take in waist ~2cm"]
  },
  "context": {
    "occasion": "...",
    "dress_code": "...",
    "weather": {"temp_c":..., "condition":"..."},
    "constraints": ["..."]
  },
  "looks": [
    {
      "id": "look-1",
      "label": "casual|outdoor|basic|smart_casual",
      "score": 0.85,
      "palette": ["navy","white","olive"],
      "pieces": [
        {
          "slot": "top|bottom|layer|outer|shoes|accessory",
          "category": "tshirt|trousers|jeans|...",
          "subtype": "crewneck|straight|tapered|...",
          "color_family": "navy|white|...",
          "pattern": "solid|micro_stripe|...",
          "fit_tags": ["regular","tapered","high_rise"],
          "material": "cotton|wool|...",
          "suggestion_type": "canonical",
          "reference": {
            "title": "Slim Chino",
            "description": "Tapered fit chino in khaki"
          }
        }
      ],
      "rationale": [
        "Echoes anchor's color with complementary neutrals",
        "Tapered fit balances proportions for rectangle body"
      ]
    }
  ],
  "care_and_maintenance": [
    "Air-dry knits to avoid shrinkage.",
    "Use cedar blocks for wool storage."
  ],
  "diagnostics": {
    "normalization": ["mapped categories"],
    "inference_gaps": ["material unknown"],
    "low_confidence": []
  }
}

Return ONLY valid JSON. No markdown, no explanations outside JSON."""

        # Format our actual inventory for the AI
        inventory_text = self._format_inventory_for_prompt()
        
        # Get weather info
        temp_c = request_data['context']['weather'].get('temp_c', 20)
        weather_type = request_data['context']['weather'].get('type', 'mild')
        
        user_prompt = f"""Generate 6 complete outfits from this anchor item:

{json.dumps(request_data, indent=2)}

CRITICAL RULES - YOU MUST FOLLOW THESE EXACTLY:
==========================================
1. ONLY use items from the AVAILABLE INVENTORY below
2. DO NOT suggest ANY items we don't have in our inventory
3. Match colors and product names EXACTLY as listed
4. If we don't have an item in the right color, DON'T suggest it
5. Weather: {temp_c}°C ({weather_type}) - choose appropriate pieces

AVAILABLE INVENTORY (OUR ONLY ITEMS):
==========================================
{inventory_text}

WEATHER-BASED REQUIREMENTS:
- Temperature: {temp_c}°C
- Weather: {weather_type}
- For cold weather (<15°C): Include jackets and hoodies
- For warm weather (>25°C): Use t-shirts and shorts
- For moderate weather: Mix of t-shirts, hoodies, and jeans

OUTFIT REQUIREMENTS:
- Generate exactly 6 looks: 2 casual, 2 outdoor/active, 2 smart casual
- Each look must be distinct (different pieces)
- ONLY use exact product names from inventory above
- Each piece must have a "matched_product_name" field with the EXACT name from inventory
- Provide 2-4 rationale bullets per look explaining why these items work together
- Consider weather appropriateness
- Return valid JSON only (no markdown)"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7,
                max_tokens=4000
            )
            
            # Parse response
            content = response.choices[0].message.content.strip()
            
            # Remove markdown code blocks if present
            if content.startswith('```'):
                content = content.split('```')[1]
                if content.startswith('json'):
                    content = content[4:]
                content = content.strip()
            
            result = json.loads(content)
            print(f"✅ OpenAI generated {len(result.get('looks', []))} outfits")
            return result
            
        except json.JSONDecodeError as e:
            print(f"❌ Failed to parse OpenAI response: {e}")
            raise
        except Exception as e:
            print(f"❌ OpenAI API error: {e}")
            raise
    
    def _get_care_tips(self, anchor: Dict) -> List[str]:
        """Get care and maintenance tips."""
        tips = []
        
        material_tips = {
            'wool': "Air dry wool items to prevent shrinkage",
            'cotton': "Wash in cold water to prevent fading",
            'denim': "Wash inside out, hang dry to preserve color",
            'leather': "Condition regularly and store in breathable bags"
        }
        
        material = anchor.get('material', 'cotton')
        if material in material_tips:
            tips.append(material_tips[material])
        
        tips.extend([
            "Store in a cool, dry place",
            "Follow care label instructions",
            "Consider professional cleaning for delicate items"
        ])
        
        return tips[:3]
    
    def _infer_formality(self, anchor: Dict) -> str:
        """Infer formality level from anchor attributes."""
        formal_categories = ['blazer', 'suit', 'dress shirt', 'trousers', 'oxfords']
        casual_categories = ['tshirt', 'hoodie', 'sweatshirt', 'jeans', 'sneakers']
        
        if anchor['category'] in formal_categories:
            return 'business_casual'
        elif anchor['category'] in casual_categories:
            return 'casual'
        else:
            return 'smart_casual'

