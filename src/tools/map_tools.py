"""
Google Maps integration tools for location and places functionality
"""

import os
from typing import List, Dict, Optional, Tuple
import requests


class GoogleMapsTools:
    """Tools for Google Maps API integration"""

    def __init__(self):
        self.api_key = os.getenv("GOOGLE_MAPS_API_KEY")
        self.base_url = "https://maps.googleapis.com/maps/api"

    def geocode_location(self, location: str) -> Optional[Dict]:
        """Convert location name to coordinates"""
        if not self.api_key:
            return None

        url = f"{self.base_url}/geocode/json"
        params = {"address": location, "key": self.api_key}

        try:
            response = requests.get(url, params=params)
            data = response.json()

            if data["status"] == "OK" and data["results"]:
                result = data["results"][0]
                return {
                    "formatted_address": result["formatted_address"],
                    "latitude": result["geometry"]["location"]["lat"],
                    "longitude": result["geometry"]["location"]["lng"],
                    "place_id": result.get("place_id"),
                }
        except Exception as e:
            print(f"Geocoding error: {e}")

        return None

    def find_nearby_places(
        self, location: str, place_type: str = "tourist_attraction", radius: int = 10000
    ) -> List[Dict]:
        """Find places near a location"""
        if not self.api_key:
            return []

        # First geocode the location
        coords = self.geocode_location(location)
        if not coords:
            return []

        url = f"{self.base_url}/place/nearbysearch/json"
        params = {
            "location": f"{coords['latitude']},{coords['longitude']}",
            "radius": radius,
            "type": place_type,
            "key": self.api_key,
        }

        try:
            response = requests.get(url, params=params)
            data = response.json()

            if data["status"] == "OK":
                places = []
                for place in data.get("results", [])[:10]:  # Limit to 10 results
                    places.append(
                        {
                            "name": place.get("name"),
                            "address": place.get("vicinity"),
                            "rating": place.get("rating"),
                            "price_level": place.get("price_level"),
                            "types": place.get("types", []),
                            "place_id": place.get("place_id"),
                        }
                    )
                return places

        except Exception as e:
            print(f"Places search error: {e}")

        return []

    def get_place_details(self, place_id: str) -> Optional[Dict]:
        """Get detailed information about a specific place"""
        if not self.api_key or not place_id:
            return None

        url = f"{self.base_url}/place/details/json"
        params = {
            "place_id": place_id,
            "fields": "name,formatted_address,formatted_phone_number,website,opening_hours,rating,reviews,photos",
            "key": self.api_key,
        }

        try:
            response = requests.get(url, params=params)
            data = response.json()

            if data["status"] == "OK" and "result" in data:
                return data["result"]

        except Exception as e:
            print(f"Place details error: {e}")

        return None


class MockMapsTools:
    """Mock implementation for when Google Maps API is not available"""

    def geocode_location(self, location: str) -> Optional[Dict]:
        """Mock geocoding"""
        return {
            "formatted_address": f"{location}, Mock State, Mock Country",
            "latitude": 37.7749,  # San Francisco coords as default
            "longitude": -122.4194,
            "place_id": "mock_place_id",
        }

    def find_nearby_places(
        self, location: str, place_type: str = "tourist_attraction", radius: int = 10000
    ) -> List[Dict]:
        """Mock places search"""
        mock_places = [
            {
                "name": "Mock Attraction 1",
                "address": "Mock Address 1",
                "rating": 4.5,
                "types": ["tourist_attraction"],
            },
            {
                "name": "Mock Restaurant",
                "address": "Mock Address 2",
                "rating": 4.2,
                "types": ["restaurant"],
            },
            {
                "name": "Mock Museum",
                "address": "Mock Address 3",
                "rating": 4.8,
                "types": ["museum"],
            },
        ]
        return mock_places[:3]  # Return subset based on type

    def get_place_details(self, place_id: str) -> Optional[Dict]:
        """Mock place details"""
        return {
            "name": "Mock Place",
            "formatted_address": "123 Mock Street, Mock City",
            "rating": 4.5,
            "website": "https://mockplace.com",
        }


# Factory function to get appropriate maps tool
def get_maps_tools():
    """Get maps tools - real or mock based on API key availability"""
    if os.getenv("GOOGLE_MAPS_API_KEY"):
        return GoogleMapsTools()
    else:
        print("⚠️  Google Maps API key not found - using mock data")
        return MockMapsTools()
