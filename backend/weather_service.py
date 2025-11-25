"""
Weather Service for Loque AI
Fetches user location and weather data to inform outfit recommendations.
"""

import os
import requests
from typing import Dict, Optional
from dotenv import load_dotenv

load_dotenv()

# Free weather API - OpenWeatherMap
WEATHER_API_KEY = os.getenv('OPENWEATHER_API_KEY', '')
WEATHER_API_URL = "http://api.openweathermap.org/data/2.5/weather"
GEOCODING_API_URL = "http://api.openweathermap.org/geo/1.0/reverse"

# IP-based location service (free, no API key needed)
IP_LOCATION_API = "http://ip-api.com/json/"


class WeatherService:
    """Service to fetch weather data based on user location."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize weather service."""
        self.api_key = api_key or WEATHER_API_KEY
        self.has_api_key = bool(self.api_key)
    
    def get_location_from_ip(self, ip_address: Optional[str] = None) -> Optional[Dict]:
        """
        Get location from IP address using free IP geolocation service.
        
        Args:
            ip_address: Optional IP address. If None, uses requester's IP.
        
        Returns:
            Dict with lat, lon, city, country or None if failed
        """
        try:
            url = IP_LOCATION_API
            if ip_address:
                url += ip_address
            
            response = requests.get(url, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                
                if data.get('status') == 'success':
                    return {
                        'lat': data.get('lat'),
                        'lon': data.get('lon'),
                        'city': data.get('city'),
                        'country': data.get('country'),
                        'region': data.get('regionName')
                    }
        except Exception as e:
            print(f"  ⚠️  IP location error: {e}")
        
        return None
    
    def get_weather(self, lat: float, lon: float) -> Optional[Dict]:
        """
        Fetch weather data for given coordinates.
        
        Args:
            lat: Latitude
            lon: Longitude
        
        Returns:
            Weather data dict or None if failed
        """
        if not self.has_api_key:
            print("  ⚠️  No OpenWeather API key - using default weather")
            return self._get_default_weather()
        
        try:
            params = {
                'lat': lat,
                'lon': lon,
                'appid': self.api_key,
                'units': 'metric'  # Celsius
            }
            
            response = requests.get(WEATHER_API_URL, params=params, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                
                return {
                    'temp_c': data['main']['temp'],
                    'temp_f': data['main']['temp'] * 9/5 + 32,
                    'feels_like_c': data['main']['feels_like'],
                    'feels_like_f': data['main']['feels_like'] * 9/5 + 32,
                    'humidity': data['main']['humidity'],
                    'description': data['weather'][0]['description'],
                    'main': data['weather'][0]['main'],
                    'wind_speed': data['wind']['speed'],
                    'location': data['name']
                }
            else:
                print(f"  ⚠️  Weather API error: {response.status_code}")
                return self._get_default_weather()
                
        except Exception as e:
            print(f"  ⚠️  Weather fetch error: {e}")
            return self._get_default_weather()
    
    def get_weather_by_ip(self, ip_address: Optional[str] = None) -> Dict:
        """
        Get weather data based on IP address.
        
        Args:
            ip_address: Optional IP address
        
        Returns:
            Weather data with location info
        """
        # Get location from IP
        location = self.get_location_from_ip(ip_address)
        
        if not location:
            print("  ⚠️  Could not determine location, using default weather")
            return {
                'location': {
                    'city': 'Unknown',
                    'country': 'Unknown'
                },
                'weather': self._get_default_weather()
            }
        
        # Get weather for location
        weather = self.get_weather(location['lat'], location['lon'])
        
        return {
            'location': {
                'city': location.get('city', 'Unknown'),
                'country': location.get('country', 'Unknown'),
                'region': location.get('region', '')
            },
            'weather': weather or self._get_default_weather()
        }
    
    @staticmethod
    def _get_default_weather() -> Dict:
        """Return default moderate weather when API unavailable."""
        return {
            'temp_c': 20,
            'temp_f': 68,
            'feels_like_c': 20,
            'feels_like_f': 68,
            'humidity': 60,
            'description': 'moderate',
            'main': 'Clear',
            'wind_speed': 5,
            'location': 'Unknown'
        }
    
    @staticmethod
    def get_weather_category(weather: Dict) -> str:
        """
        Categorize weather for outfit recommendations.
        
        Returns:
            'hot', 'warm', 'mild', 'cool', 'cold', 'rainy', 'windy'
        """
        temp_c = weather.get('temp_c', 20)
        main = weather.get('main', '').lower()
        wind = weather.get('wind_speed', 0)
        
        # Check for special conditions first
        if 'rain' in main or 'drizzle' in main:
            return 'rainy'
        
        if wind > 25:  # Strong wind (km/h)
            return 'windy'
        
        # Temperature-based categories
        if temp_c >= 30:
            return 'hot'
        elif temp_c >= 22:
            return 'warm'
        elif temp_c >= 15:
            return 'mild'
        elif temp_c >= 8:
            return 'cool'
        else:
            return 'cold'
    
    @staticmethod
    def get_outfit_suggestions(weather: Dict) -> Dict:
        """
        Get outfit suggestions based on weather.
        
        Returns:
            Dict with layers, materials, and style suggestions
        """
        category = WeatherService.get_weather_category(weather)
        temp_c = weather.get('temp_c', 20)
        
        suggestions = {
            'hot': {
                'layers': ['light', 'breathable'],
                'avoid_layers': ['jacket', 'sweater', 'coat'],
                'materials': ['cotton', 'linen', 'light fabrics'],
                'bottoms': ['shorts', 'light pants', 'skirt'],
                'footwear': ['sandals', 'sneakers', 'loafers'],
                'advice': 'Light, breathable fabrics. Stay cool and comfortable.'
            },
            'warm': {
                'layers': ['light', 'optional light layer'],
                'avoid_layers': ['heavy jacket', 'coat'],
                'materials': ['cotton', 'light denim', 'breathable fabrics'],
                'bottoms': ['jeans', 'chinos', 'shorts'],
                'footwear': ['sneakers', 'loafers', 'sandals'],
                'advice': 'Comfortable casual wear. Light layers optional.'
            },
            'mild': {
                'layers': ['light jacket', 'cardigan', 'hoodie'],
                'avoid_layers': ['heavy coat'],
                'materials': ['cotton', 'denim', 'light wool'],
                'bottoms': ['jeans', 'chinos', 'pants'],
                'footwear': ['sneakers', 'boots', 'loafers'],
                'advice': 'Perfect layering weather. Light jacket recommended.'
            },
            'cool': {
                'layers': ['jacket', 'sweater', 'hoodie', 'cardigan'],
                'avoid_layers': [],
                'materials': ['wool', 'fleece', 'denim', 'heavier cotton'],
                'bottoms': ['jeans', 'pants', 'chinos'],
                'footwear': ['boots', 'sneakers', 'closed shoes'],
                'advice': 'Layer up! Jacket or sweater essential.'
            },
            'cold': {
                'layers': ['coat', 'jacket', 'sweater', 'scarf'],
                'avoid_layers': [],
                'materials': ['wool', 'fleece', 'down', 'thick fabrics'],
                'bottoms': ['jeans', 'warm pants', 'thermal layers'],
                'footwear': ['boots', 'warm shoes'],
                'advice': 'Bundle up! Multiple layers and warm materials.'
            },
            'rainy': {
                'layers': ['waterproof jacket', 'rain coat'],
                'avoid_layers': [],
                'materials': ['waterproof', 'quick-dry fabrics'],
                'bottoms': ['jeans', 'water-resistant pants'],
                'footwear': ['waterproof boots', 'water-resistant shoes'],
                'advice': 'Stay dry! Waterproof outer layer essential.'
            },
            'windy': {
                'layers': ['windbreaker', 'jacket'],
                'avoid_layers': [],
                'materials': ['wind-resistant fabrics', 'tightly woven'],
                'bottoms': ['jeans', 'sturdy pants'],
                'footwear': ['secure footwear', 'boots'],
                'advice': 'Wind protection! Windbreaker or jacket recommended.'
            }
        }
        
        result = suggestions.get(category, suggestions['mild'])
        result['category'] = category
        result['temp_c'] = temp_c
        result['temp_f'] = weather.get('temp_f', temp_c * 9/5 + 32)
        
        return result


# Quick test function
def test_weather_service():
    """Test the weather service."""
    service = WeatherService()
    
    print("🌤️  Testing Weather Service...")
    print("=" * 50)
    
    # Test IP location
    location = service.get_location_from_ip()
    if location:
        print(f"📍 Location: {location['city']}, {location['country']}")
        print(f"   Coordinates: {location['lat']}, {location['lon']}")
    
    # Test weather fetch
    weather_data = service.get_weather_by_ip()
    weather = weather_data['weather']
    
    print(f"\n🌡️  Weather:")
    print(f"   Temperature: {weather['temp_c']}°C / {weather['temp_f']}°F")
    print(f"   Feels like: {weather['feels_like_c']}°C")
    print(f"   Condition: {weather['description']}")
    print(f"   Humidity: {weather['humidity']}%")
    
    # Test outfit suggestions
    category = service.get_weather_category(weather)
    suggestions = service.get_outfit_suggestions(weather)
    
    print(f"\n👔 Outfit Suggestions ({category}):")
    print(f"   Layers: {', '.join(suggestions['layers'])}")
    print(f"   Materials: {', '.join(suggestions['materials'])}")
    print(f"   Advice: {suggestions['advice']}")


if __name__ == "__main__":
    test_weather_service()

