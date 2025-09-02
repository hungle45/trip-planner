"""
Data models for the trip planner application using Pydantic
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Union
from datetime import datetime
from enum import Enum


class TripType(str, Enum):
    """Types of trips supported"""

    ROMANTIC = "romantic"
    FRIENDS = "friends"
    FAMILY = "family"
    ADVENTURE = "adventure"
    RELAXED = "relaxed"
    CULTURAL = "cultural"
    FOODIE = "foodie"


class BudgetRange(str, Enum):
    """Budget categories"""

    LOW = "budget_friendly"  # Under $50 per person per day
    MEDIUM = "moderate"  # $50-150 per person per day
    HIGH = "premium"  # $150+ per person per day


class ActivityCategory(str, Enum):
    """Types of activities"""

    OUTDOOR = "outdoor"
    INDOOR = "indoor"
    CULTURAL = "cultural"
    FOOD = "food_and_drink"
    ENTERTAINMENT = "entertainment"
    SHOPPING = "shopping"
    WELLNESS = "wellness"
    NIGHTLIFE = "nightlife"


class UserPreferences(BaseModel):
    """User preferences for trip planning"""

    budget_range: BudgetRange
    interests: List[str] = Field(description="Activities and interests", default=[])
    dietary_restrictions: Optional[List[str]] = None
    accessibility_needs: Optional[str] = None
    transportation_preference: Optional[str] = None
    activity_level: Optional[str] = Field(
        default="moderate", description="low, moderate, high"
    )


class GroupMember(BaseModel):
    """Individual group member information"""

    name: str
    age_group: Optional[str] = None  # "adult", "teen", "child"
    preferences: Optional[UserPreferences] = None
    is_organizer: bool = False


class Location(BaseModel):
    """Location information"""

    name: str
    address: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    country: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    place_id: Optional[str] = None  # Google Places ID


class Activity(BaseModel):
    """Individual activity or recommendation"""

    name: str
    description: str
    location: Location
    category: ActivityCategory
    estimated_cost_per_person: Optional[float] = None
    duration_minutes: Optional[int] = None
    rating: Optional[float] = Field(None, ge=0, le=5)
    tags: List[str] = []
    booking_url: Optional[str] = None
    phone: Optional[str] = None
    website: Optional[str] = None
    hours: Optional[Dict[str, str]] = None  # {"monday": "9am-5pm", etc.}


class WeatherInfo(BaseModel):
    """Weather information for planning"""

    date: datetime
    temperature_high: Optional[float] = None
    temperature_low: Optional[float] = None
    conditions: Optional[str] = None  # "sunny", "rainy", "cloudy", etc.
    precipitation_chance: Optional[float] = Field(None, ge=0, le=1)
    wind_speed: Optional[float] = None
    recommendations: List[str] = []  # Weather-based activity suggestions


class TimeSlot(BaseModel):
    """Time slot for activities in itinerary"""

    start_time: datetime
    end_time: datetime
    activity: Activity
    notes: Optional[str] = None


class DayPlan(BaseModel):
    """Plan for a single day"""

    date: datetime
    time_slots: List[TimeSlot] = []
    weather: Optional[WeatherInfo] = None
    daily_budget: Optional[float] = None
    transportation_notes: Optional[str] = None


class TripItinerary(BaseModel):
    """Complete trip itinerary"""

    trip_id: str = Field(
        default_factory=lambda: f"trip_{int(datetime.now().timestamp())}"
    )
    title: str
    location: Location
    start_date: datetime
    end_date: datetime
    group_size: int
    trip_type: TripType
    day_plans: List[DayPlan] = []
    estimated_total_cost: Optional[float] = None
    budget_per_person: Optional[float] = None
    notes: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: Optional[datetime] = None


class PlanningStage(str, Enum):
    """Current stage in the planning process"""

    INITIAL = "initial"
    COLLECTING_BASIC_INFO = "collecting_basic_info"
    GATHERING_PREFERENCES = "gathering_preferences"
    GENERATING_ACTIVITIES = "generating_activities"
    REFINING_PLAN = "refining_plan"
    FINALIZING = "finalizing"
    COMPLETED = "completed"


class TripPlanningSession(BaseModel):
    """Current planning session state"""

    session_id: str = Field(
        default_factory=lambda: f"session_{int(datetime.now().timestamp())}"
    )
    user_preferences: Optional[UserPreferences] = None
    group_members: List[GroupMember] = []
    target_location: Optional[str] = None
    current_itinerary: Optional[TripItinerary] = None
    conversation_history: List[Dict] = []
    planning_stage: PlanningStage = PlanningStage.INITIAL
    last_updated: datetime = Field(default_factory=datetime.now)
