"""
Main trip planning agent using LangGraph for workflow orchestration with multi-user support
"""

from datetime import datetime
from typing import Annotated, List, TypedDict, Literal, Dict, Any, Optional
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from src.models.trip_models import TripPlanningSession, UserPreferences, PlanningStage
from src.agents.multi_user_manager import MultiUserManager
from pydantic import BaseModel, Field
import json


# Structured output models for AI extraction
class UserConsentAnalysis(BaseModel):
    """Analysis of user consent and preferences"""

    has_implicit_consent: bool = Field(
        description="Whether user is giving implicit consent to proceed (e.g., 'up to you', 'choose for me', 'whatever')"
    )
    consent_type: Optional[str] = Field(
        description="Type of consent: 'explicit' or 'implicit' or None"
    )
    user_intent: str = Field(
        description="What the user is trying to communicate: 'provide_budget', 'provide_interests', 'give_consent', 'ask_question', 'other'"
    )
    confidence: float = Field(description="Confidence level (0.0-1.0) in the analysis")


class TravelPreferences(BaseModel):
    """Extracted travel preferences from user input"""

    budget_tier: Optional[Literal["budget_friendly", "moderate", "premium"]] = Field(
        description="Budget category based on user input"
    )
    interests: List[
        Literal["outdoor", "food", "cultural", "nightlife", "shopping", "wellness"]
    ] = Field(default=[], description="List of activity interests")
    specific_requirements: List[str] = Field(
        default=[], description="Any specific requirements mentioned"
    )


class PlanningDecision(BaseModel):
    """Decision on how to proceed with trip planning"""

    action: Literal[
        "generate_itinerary",
        "ask_for_budget",
        "ask_for_interests",
        "ask_for_clarification",
    ] = Field(description="Next action to take")
    reason: str = Field(description="Reasoning for the decision")
    response_message: str = Field(description="Suggested response message to user")


class AgentState(TypedDict):
    """State shared across all agent nodes"""

    messages: Annotated[List[BaseMessage], add_messages]
    session: TripPlanningSession
    current_stage: PlanningStage
    extracted_info: Dict[str, Any]


class TripPlannerAgent:
    """Main trip planning agent orchestrating the entire workflow with multi-user support"""

    def __init__(self, openrouter_client):
        self.client = openrouter_client
        self.user_manager = MultiUserManager()
        # Compile the graph with checkpointer for persistence
        self.graph = self._build_workflow().compile(
            checkpointer=self.user_manager.get_checkpointer()
        )

    def _build_workflow(self) -> StateGraph[AgentState]:
        """Build the LangGraph workflow with proper nodes and edges"""
        workflow = StateGraph(AgentState)

        # Add nodes for different planning stages
        workflow.add_node("collect_basic_info", self.collect_basic_info_node)
        workflow.add_node("gather_preferences", self.gather_preferences_node)
        workflow.add_node("generate_activities", self.generate_activities_node)
        workflow.add_node("refine_plan", self.refine_plan_node)
        workflow.add_node("complete_plan", self.complete_plan_node)

        # Set entry point based on initial stage
        workflow.set_entry_point("collect_basic_info")

        # Define transitions based on stage changes
        workflow.add_conditional_edges(
            "collect_basic_info",
            self.route_next_stage,
            {
                "gather_preferences": "gather_preferences",
                "collect_basic_info": END,  # Stay in same stage, end this turn
                "complete": "complete_plan",
            },
        )

        workflow.add_conditional_edges(
            "gather_preferences",
            self.route_next_stage,
            {
                "generate_activities": "generate_activities",
                "gather_preferences": END,  # Stay in same stage, end this turn
                "complete": "complete_plan",
            },
        )

        workflow.add_conditional_edges(
            "generate_activities",
            self.route_next_stage,
            {
                "refine_plan": "refine_plan",
                "generate_activities": END,  # Stay in same stage, end this turn
                "complete": "complete_plan",
            },
        )

        workflow.add_conditional_edges(
            "refine_plan",
            self.route_next_stage,
            {
                "complete": "complete_plan",
                "refine_plan": END,  # Stay in same stage, end this turn
            },
        )

        # Complete plan always ends
        workflow.add_edge("complete_plan", END)

        return workflow

    WELCOME_MESSAGE = "Hello! I'm here to help you plan an amazing weekend trip. Where are you thinking of going?"

    # Constants for routing
    VALID_STAGE_NAMES = {
        "collect_basic_info": "collect_basic_info",
        "gather_preferences": "gather_preferences",
        "generate_activities": "generate_activities",
        "refine_plan": "refine_plan",
        "complete": "complete",
    }

    # Constants for consent detection
    CONSENT_PHRASES = [
        "up to you",
        "choose for me",
        "decide",
        "whatever",
        "surprise me",
        "you choose",
        "chooose",
        "your choice",
        "you pick",
        "go ahead",
    ]

    def route_next_stage(self, state: AgentState) -> str:
        """Determine the next stage based on current session state using AI"""
        session = state.get("session", TripPlanningSession())
        current_stage = session.planning_stage

        self._log_routing_debug_info(session, current_stage)

        # Use fallback logic for now as it's more reliable for workflow routing
        # The AI routing sometimes returns invalid edges for the current node context
        return self._get_fallback_routing_decision(session, current_stage)

    def _log_routing_debug_info(
        self, session: TripPlanningSession, current_stage: PlanningStage
    ) -> None:
        """Log debug information for routing decisions"""
        print("🔄 ROUTING DEBUG:")
        print(f"   Session stage: {current_stage.value}")
        print(f"   Has location: {bool(session.target_location)}")
        print(f"   Has group: {bool(session.group_members)}")
        print(f"   Has preferences: {bool(session.user_preferences)}")

    def _get_ai_routing_decision(
        self, session: TripPlanningSession, current_stage: PlanningStage
    ) -> str:
        """Get routing decision from AI"""
        routing_prompt = self._build_routing_prompt(session, current_stage)

        response = self.client.get_completion(
            messages=[{"role": "user", "content": routing_prompt}],
            max_tokens=50,
            temperature=0.1,
        )

        stage_name = response.strip().lower()
        mapped_stage = self.VALID_STAGE_NAMES.get(stage_name, "collect_basic_info")
        print(f"AI routing: '{stage_name}' -> '{mapped_stage}'")
        return mapped_stage

    def _build_routing_prompt(
        self, session: TripPlanningSession, current_stage: PlanningStage
    ) -> str:
        """Build the prompt for AI routing decision"""
        return f"""
        You are a workflow router for a travel planning system. Based on the current session state, determine which stage to route to next.
        
        Current planning stage: {current_stage.value}
        Target location: {session.target_location or "Not provided"}
        Group size: {len(session.group_members) if session.group_members else "Not provided"}
        Has preferences: {session.user_preferences is not None}
        
        Routing rules:
        - From "initial" or "collecting_basic_info": go to "gather_preferences" if have location & group, else stay "collect_basic_info"
        - From "gathering_preferences": go to "generate_activities" if have preferences, else stay "gather_preferences"
        - From "generating_activities": go to "refine_plan" 
        - From "refining_plan": go to "complete" if done, else stay "refine_plan"
        - From "completed": go to "complete"
        
        Respond with ONLY the stage name (no quotes, no extra text).
        """

    def _get_fallback_routing_decision(
        self, session: TripPlanningSession, current_stage: PlanningStage
    ) -> str:
        """Get fallback routing decision when AI fails"""
        print(f"Fallback routing from session stage: {current_stage.value}")

        # Map planning stages to appropriate routing logic
        stage_handlers = {
            PlanningStage.INITIAL: self._route_from_initial_stage,
            PlanningStage.COLLECTING_BASIC_INFO: self._route_from_basic_info_stage,
            PlanningStage.GATHERING_PREFERENCES: self._route_from_preferences_stage,
            PlanningStage.GENERATING_ACTIVITIES: self._route_from_activities_stage,
            PlanningStage.REFINING_PLAN: self._route_from_refining_stage,
            PlanningStage.COMPLETED: self._route_from_completed_stage,
        }

        handler = stage_handlers.get(current_stage)
        if handler:
            return handler(session)
        else:
            print(f"⚠️  Unknown stage {current_stage}, defaulting to collect_basic_info")
            return "collect_basic_info"

    def _route_from_initial_stage(self, session: TripPlanningSession) -> str:
        """Route from initial stage"""
        return self._route_from_basic_info_stage(session)

    def _route_from_basic_info_stage(self, session: TripPlanningSession) -> str:
        """Route from basic info collection stage"""
        if session.target_location and session.group_members:
            return "gather_preferences"
        return "collect_basic_info"

    def _route_from_preferences_stage(self, session: TripPlanningSession) -> str:
        """Route from preferences gathering stage"""
        if session.user_preferences and session.user_preferences.interests:
            return "generate_activities"
        return "gather_preferences"

    def _route_from_activities_stage(self, session: TripPlanningSession) -> str:
        """Route from activities generation stage"""
        if session.user_preferences and session.user_preferences.interests:
            return "generate_activities"
        return "gather_preferences"

    def _route_from_refining_stage(self, session: TripPlanningSession) -> str:
        """Route from plan refining stage"""
        return "refine_plan"

    def _route_from_completed_stage(self, session: TripPlanningSession) -> str:
        """Route from completed stage"""
        return "complete"

    def collect_basic_info_node(self, state: AgentState) -> Dict:
        """Node for collecting basic trip information"""
        messages = state.get("messages", [])
        session = state.get("session", TripPlanningSession())

        # Get the latest user input
        user_input = ""
        if messages and isinstance(messages[-1], HumanMessage):
            user_input = str(messages[-1].content)

        # Extract basic information
        extracted_info = self._extract_basic_info(user_input)

        # Handle the basic info collection
        response = self._handle_basic_info_collection(session, extracted_info)

        return {
            "messages": [AIMessage(content=response)],
            "current_stage": session.planning_stage,
            "session": session,
            "extracted_info": extracted_info,
        }

    def gather_preferences_node(self, state: AgentState) -> Dict:
        """Node for gathering user preferences"""
        messages = state.get("messages", [])
        session = state.get("session", TripPlanningSession())

        # Get the latest user input
        user_input = ""
        if messages and isinstance(messages[-1], HumanMessage):
            user_input = str(messages[-1].content)

        # Extract preferences
        extracted_info = self._extract_preferences(user_input)

        # Handle preferences collection
        response = self._handle_preferences_collection(session, user_input)

        return {
            "messages": [AIMessage(content=response)],
            "current_stage": session.planning_stage,
            "session": session,
            "extracted_info": extracted_info,
        }

    def generate_activities_node(self, state: AgentState) -> Dict:
        """Node for generating activity recommendations"""
        session = state.get("session", TripPlanningSession())

        # Generate activities based on collected info
        response = self._handle_activity_generation(session)

        return {
            "messages": [AIMessage(content=response)],
            "current_stage": session.planning_stage,
            "session": session,
            "extracted_info": {},
        }

    def refine_plan_node(self, state: AgentState) -> Dict:
        """Node for refining the trip plan"""
        messages = state.get("messages", [])
        session = state.get("session", TripPlanningSession())

        # Get the latest user input
        user_input = ""
        if messages and isinstance(messages[-1], HumanMessage):
            user_input = str(messages[-1].content)

        # Handle plan refinement
        response = self._handle_plan_refinement(user_input, session)

        return {
            "messages": [AIMessage(content=response)],
            "current_stage": session.planning_stage,
            "session": session,
            "extracted_info": {},
        }

    def complete_plan_node(self, state: AgentState) -> Dict:
        """Node for completing the planning process"""
        response = "Thanks for using the trip planner! Have a great trip!"
        session = state.get("session", TripPlanningSession())

        return {
            "messages": [AIMessage(content=response)],
            "current_stage": PlanningStage.COMPLETED,
            "session": session,
            "extracted_info": {},
        }

    def _handle_basic_info_collection(
        self, session: TripPlanningSession, extracted_info: Dict[str, Any]
    ) -> str:
        """Handle basic information collection phase using AI"""

        # Update session with extracted info (only if we have valid new info)
        if extracted_info.get("location") and extracted_info["location"] not in [
            "somewhere chill",
            "anywhere",
            "peaceful place",
        ]:
            session.target_location = extracted_info["location"]
        if extracted_info.get("group_size"):
            from src.models.trip_models import GroupMember

            session.group_members = [
                GroupMember(name=f"Member {i+1}")
                for i in range(extracted_info["group_size"])
            ]

        try:
            # Use AI to determine next response based on current session state
            context_prompt = f"""
            You are a travel planning assistant. Based on the current session information, determine what to ask the user next.
            
            Current session state:
            - Target location: {session.target_location or "Not provided"}
            - Group size: {len(session.group_members) if session.group_members else "Not provided"}
            - Planning stage: Collecting basic information
            
            Guidelines:
            1. If no location is provided, ask for the destination
            2. If location is provided but no group size, ask how many people are going
            3. If both location and group size are provided, move to preferences and ask about budget
            4. Be friendly and encouraging
            5. Keep responses concise and focused on one question at a time
            
            Provide a natural, conversational response (no JSON, just the response text).
            """

            response = self.client.get_completion(
                messages=[{"role": "user", "content": context_prompt}],
                max_tokens=150,
                temperature=0.7,
            )

            # Update planning stage based on what information we have
            if session.target_location and session.group_members:
                session.planning_stage = PlanningStage.GATHERING_PREFERENCES
            elif session.target_location or session.group_members:
                session.planning_stage = PlanningStage.COLLECTING_BASIC_INFO
            else:
                session.planning_stage = PlanningStage.COLLECTING_BASIC_INFO

            return response.strip()

        except Exception as e:
            print(f"AI response generation failed: {e}, using fallback")
            # Fallback logic
            if not session.target_location:
                return "Hello! I'm here to help you plan an amazing weekend trip. Where are you thinking of going?"
            elif not session.group_members:
                return f"Great choice! {session.target_location} sounds wonderful. How many people will be going on this trip?"
            else:
                session.planning_stage = PlanningStage.GATHERING_PREFERENCES
                return f"Perfect! So it's {len(session.group_members)} people going to {session.target_location}. Now let's talk about your preferences. What's your budget range for this trip - budget-friendly, moderate, or premium?"

    def _handle_preferences_collection(
        self,
        session: TripPlanningSession,
        user_input: str = "",
    ) -> str:
        """Handle preferences collection phase using AI-powered analysis"""

        # Use AI to analyze user consent, extract preferences, and decide next action
        consent, preferences, decision = self._analyze_user_consent_and_preferences(
            user_input, session
        )

        # Update session with extracted preferences
        if preferences.budget_tier or preferences.interests:
            if not session.user_preferences:
                from src.models.trip_models import UserPreferences, BudgetRange

                session.user_preferences = UserPreferences(
                    budget_range=BudgetRange.MEDIUM
                )

            # Update budget if extracted
            if preferences.budget_tier:
                from src.models.trip_models import BudgetRange

                budget_map = {
                    "budget_friendly": BudgetRange.LOW,
                    "moderate": BudgetRange.MEDIUM,
                    "premium": BudgetRange.HIGH,
                }
                session.user_preferences.budget_range = budget_map[
                    preferences.budget_tier
                ]
                print(f"💰 EXTRACTED BUDGET: {preferences.budget_tier}")

            # Update interests if extracted
            if preferences.interests:
                session.user_preferences.interests.extend(preferences.interests)
                print(f"🎯 EXTRACTED INTERESTS: {preferences.interests}")

        # Handle consent - if user gives implicit consent, set defaults and proceed
        if consent.has_implicit_consent:
            print(
                f"🎯 CONSENT DETECTED: {consent.consent_type} consent with {consent.confidence:.2f} confidence"
            )

            if not session.user_preferences:
                from src.models.trip_models import UserPreferences, BudgetRange

                session.user_preferences = UserPreferences(
                    budget_range=BudgetRange.MEDIUM
                )

            # Set default interest if none exists
            if not session.user_preferences.interests:
                session.user_preferences.interests.append("cultural")  # Safe default

            session.planning_stage = PlanningStage.GENERATING_ACTIVITIES
            return f"Perfect! I'll create a wonderful itinerary for {session.target_location} that matches your style. Let me put together some great recommendations..."

        # Decide next action based on AI analysis
        if decision.action == "generate_itinerary":
            session.planning_stage = PlanningStage.GENERATING_ACTIVITIES
            return decision.response_message
        else:
            # Ask for more information
            return decision.response_message

    def _handle_activity_generation(self, session: TripPlanningSession) -> str:
        """Handle activity generation phase using AI"""

        try:
            # Prepare session information for AI
            location = session.target_location or "your destination"
            group_size = len(session.group_members) if session.group_members else 1
            budget = (
                session.user_preferences.budget_range.value
                if session.user_preferences
                else "moderate"
            )
            interests = (
                session.user_preferences.interests
                if session.user_preferences and session.user_preferences.interests
                else ["general sightseeing"]
            )

            # Use AI to generate a personalized itinerary
            generation_prompt = f"""
            Create a detailed weekend trip itinerary for the following travelers:
            
            Destination: {location}
            Group size: {group_size} people
            Budget level: {budget}
            Interests: {', '.join(interests)}
            
            Please generate a comprehensive 2-day weekend itinerary that includes:
            - Specific activities and attractions that match their interests
            - Recommended restaurants and dining options
            - Timing for each activity
            - Budget-appropriate suggestions
            - Mix of must-see attractions and local experiences
            
            Format the response as a clear day-by-day schedule with times and brief descriptions.
            End with: "This itinerary balances your interests while fitting your budget. How does this look?"
            """

            response = self.client.get_completion(
                messages=[{"role": "user", "content": generation_prompt}],
                max_tokens=800,
                temperature=0.8,
            )

            session.planning_stage = PlanningStage.REFINING_PLAN
            return response.strip()

        except Exception as e:
            print(f"AI itinerary generation failed: {e}, using fallback")
            # Fallback to simple itinerary
            session.planning_stage = PlanningStage.REFINING_PLAN
            return f"""Here's a fantastic weekend itinerary for {location}:

**Saturday:**
• 9:00 AM - Start with breakfast at a local café
• 10:30 AM - Explore the main attractions 
• 1:00 PM - Lunch at a recommended restaurant
• 3:00 PM - Afternoon activity based on your interests
• 7:00 PM - Dinner and evening entertainment

**Sunday:**
• 9:00 AM - Leisurely breakfast
• 11:00 AM - Second main activity or attraction
• 1:30 PM - Lunch and some relaxation
• 3:30 PM - Final activity before heading home

This itinerary balances your interests while fitting your budget. How does this look?"""

    def _handle_plan_refinement(
        self, user_input: str, session: TripPlanningSession
    ) -> str:
        """Handle plan refinement phase using AI"""

        try:
            # Use AI to analyze user feedback and determine next action
            refinement_prompt = f"""
            You are a travel planning assistant helping a user refine their trip itinerary.
            
            User's latest message: "{user_input}"
            
            Analyze their response and determine if they:
            1. Are satisfied with the itinerary and want to finalize it
            2. Want specific changes or modifications
            3. Need more information or have questions
            
            Respond with either:
            - "FINALIZE: [congratulatory message about their completed trip plan]" - if they're satisfied
            - "MODIFY: [helpful response addressing their specific concerns and offering to make changes]" - if they want changes
            
            Look for satisfaction indicators like: "looks good", "perfect", "great", "love it", "finalize", "book", "sounds good"
            Look for change requests like: specific complaints, "but", "however", "change", "different", "instead"
            """

            response = self.client.get_completion(
                messages=[{"role": "user", "content": refinement_prompt}],
                max_tokens=200,
                temperature=0.7,
            )

            response_text = response.strip()

            if response_text.startswith("FINALIZE:"):
                session.planning_stage = PlanningStage.COMPLETED
                final_message = response_text.replace("FINALIZE:", "").strip()
                return f"{final_message} 🎉 Feel free to ask if you need any more details or recommendations."
            else:
                # Extract the modification response
                modification_response = response_text.replace("MODIFY:", "").strip()
                return modification_response

        except Exception as e:
            print(f"AI refinement analysis failed: {e}, using fallback")
            # Fallback logic
            user_lower = user_input.lower()
            if any(
                word in user_lower
                for word in [
                    "looks good",
                    "perfect",
                    "great",
                    "finalize",
                    "book",
                    "love it",
                ]
            ):
                session.planning_stage = PlanningStage.COMPLETED
                return "Perfect! Here's your complete weekend itinerary. Have an amazing trip! 🎉 Feel free to ask if you need any more details or recommendations."
            else:
                return "I'd be happy to adjust the itinerary! What specific changes would you like me to make? I can modify activities, timing, budget considerations, or add more specific recommendations."

    def _extract_basic_info(self, text: str) -> Dict[str, Any]:
        """Extract basic information from user input using AI"""
        if not text.strip():
            return {}

        try:
            # Use AI to extract location and group size information
            extraction_prompt = f"""
            Analyze the following user message and extract any travel planning information.
            
            User message: "{text}"
            
            Please return a JSON object with any of these fields if found:
            - "location": The destination city/place they want to visit (string)
            - "group_size": The number of people in their group (integer)
            - "group_type": Type of group like "couple", "family", "friends" (string)
            
            IMPORTANT: Only extract "location" if the user is specifying a travel destination (city, country, place name).
            Do NOT extract "location" for descriptions like "somewhere chill", "peaceful place", "anywhere", etc.
            
            If no information is found for a field, omit it from the JSON.
            Return ONLY valid JSON, no other text.
            
            Examples:
            - "I want to visit Paris" → {{"location": "Paris"}}
            - "We are 4 friends going to Tokyo" → {{"location": "Tokyo", "group_size": 4, "group_type": "friends"}}
            - "My partner and I are planning a trip" → {{"group_size": 2, "group_type": "couple"}}
            - "somewhere chill" → {{}}
            - "anywhere relaxing" → {{}}
            """

            response = self.client.get_completion(
                messages=[{"role": "user", "content": extraction_prompt}],
                max_tokens=200,
                temperature=0.1,
            )

            # Parse the JSON response
            import json

            extracted = json.loads(response.strip())
            return extracted if isinstance(extracted, dict) else {}

        except Exception as e:
            print(f"AI extraction failed: {e}, falling back to empty result")
            return {}

    def _extract_preferences(self, text: str) -> Dict[str, Any]:
        """Extract preferences from user input using AI"""
        if not text.strip():
            return {}

        try:
            return self._extract_preferences_with_ai(text)
        except Exception as e:
            print(
                f"AI preference extraction failed: {e}, falling back to pattern matching"
            )
            return self._extract_preferences_fallback(text)

    def _extract_preferences_with_ai(self, text: str) -> Dict[str, Any]:
        """Extract preferences using AI"""
        extraction_prompt = self._build_extraction_prompt(text)

        response = self.client.get_completion(
            messages=[{"role": "user", "content": extraction_prompt}],
            max_tokens=200,
            temperature=0.1,
        )

        import json

        extracted = json.loads(response.strip())

        if isinstance(extracted, dict) and "budget" in extracted:
            extracted = self._convert_budget_to_enum(extracted)

        return extracted if isinstance(extracted, dict) else {}

    def _build_extraction_prompt(self, text: str) -> str:
        """Build the prompt for AI preference extraction"""
        return f"""
        Analyze the following user message and extract travel preferences.
        
        User message: "{text}"
        
        Please return a JSON object with any of these fields if found:
        - "budget": One of "budget_friendly", "moderate", or "premium" (string)
        - "interests": Array of interest categories from: ["outdoor", "food", "cultural", "nightlife", "shopping", "wellness"] (array of strings)
        
        Budget guidelines:
        - "budget_friendly": cheap, affordable, low cost, budget-friendly, economical, 200k, 300k, under 500k, 100-300k, 200-300k
        - "moderate": moderate, medium, mid-range, reasonable, average, 500k-1M, "up to you", "choose for me"
        - "premium": luxury, expensive, high-end, premium, upscale, over 1M
        
        Interest guidelines:
        - "outdoor": hiking, nature, parks, beaches, sports, outdoor activities
        - "food": restaurants, dining, cuisine, cooking, food, culinary
        - "cultural": museums, art, culture, history, galleries, theater, cultural attractions, indoor, in-door, inside activities
        - "nightlife": bars, clubs, drinks, nightlife, parties, entertainment
        - "shopping": shopping, malls, stores, boutiques, markets
        - "wellness": spa, relaxation, wellness, massage, yoga, health, peace, calm, peaceful, relaxing
        
        Special interpretations:
        - "up to you", "choose for me", "whatever", "decide", "no you choose" -> {{"budget": "moderate"}}
        - "peace", "peaceful", "calm", "relaxing" -> {{"interests": ["wellness"]}}
        - "indoor", "in-door", "inside" -> {{"interests": ["cultural"]}}
        - Budget ranges like "200-300k", "under 300k", "around 200k" -> {{"budget": "budget_friendly"}}
        - Any amount with VND, USD, currency -> extract appropriate budget tier
        
        If no information is found for a field, omit it from the JSON.
        Return ONLY valid JSON, no other text.
        
        Examples:
        - "We have a moderate budget and love food" → {{"budget": "moderate", "interests": ["food"]}}
        - "Looking for luxury experiences with cultural activities" → {{"budget": "premium", "interests": ["cultural"]}}
        - "around 200k vnd per person" → {{"budget": "budget_friendly"}}
        - "it's up to you" → {{"budget": "moderate"}}
        - "I love peace" → {{"interests": ["wellness"]}}
        """

    def _convert_budget_to_enum(self, extracted: Dict[str, Any]) -> Dict[str, Any]:
        """Convert budget string to enum"""
        from src.models.trip_models import BudgetRange

        budget_map = {
            "budget_friendly": BudgetRange.LOW,
            "moderate": BudgetRange.MEDIUM,
            "premium": BudgetRange.HIGH,
        }
        extracted["budget"] = budget_map.get(extracted["budget"], BudgetRange.MEDIUM)
        return extracted

    def _extract_preferences_fallback(self, text: str) -> Dict[str, Any]:
        """Fallback pattern matching for budget and interests"""
        text_lower = text.lower()
        result = {}

        # Extract budget
        budget = self._extract_budget_fallback(text_lower)
        if budget:
            result["budget"] = budget

        # Extract interests
        interests = self._extract_interests_fallback(text_lower)
        if interests:
            result["interests"] = interests

        # Convert budget strings to enums if needed
        if "budget" in result and isinstance(result["budget"], str):
            result = self._convert_budget_to_enum(result)

        return result

    def _extract_budget_fallback(self, text_lower: str) -> Optional[str]:
        """Extract budget using pattern matching"""
        if any(
            phrase in text_lower
            for phrase in ["200k", "300k", "200-300k", "under 300k", "100-300k"]
        ):
            return "budget_friendly"
        elif any(phrase in text_lower for phrase in self.CONSENT_PHRASES):
            return "moderate"
        elif any(
            phrase in text_lower
            for phrase in ["luxury", "premium", "expensive", "1m", "million"]
        ):
            return "premium"
        return None

    def _extract_interests_fallback(self, text_lower: str) -> List[str]:
        """Extract interests using pattern matching"""
        interests = []

        interest_patterns = {
            "cultural": ["indoor", "in-door", "inside"],
            "food": ["food", "eat", "dining", "restaurant"],
            "outdoor": ["outdoor", "nature", "park", "hiking"],
            "wellness": ["peace", "calm", "relax", "wellness"],
            "shopping": ["shop", "mall", "market"],
            "nightlife": ["bar", "club", "nightlife", "party"],
        }

        for interest_type, keywords in interest_patterns.items():
            if any(word in text_lower for word in keywords):
                interests.append(interest_type)

        return interests

    def _analyze_user_consent_and_preferences(
        self, user_input: str, session: TripPlanningSession
    ) -> tuple[UserConsentAnalysis, TravelPreferences, PlanningDecision]:
        """Use AI to analyze user consent, extract preferences, and decide next action"""

        try:
            return self._analyze_with_ai(user_input, session)
        except Exception as e:
            print(f"AI analysis failed: {e}, using fallback structured analysis")
            return self._analyze_with_fallback(user_input)

    def _analyze_with_ai(
        self, user_input: str, session: TripPlanningSession
    ) -> tuple[UserConsentAnalysis, TravelPreferences, PlanningDecision]:
        """Analyze using AI"""
        analysis_prompt = self._build_analysis_prompt(user_input, session)

        response = self.client.get_completion(
            messages=[{"role": "user", "content": analysis_prompt}],
            max_tokens=400,
            temperature=0.2,
        )

        # Clean and parse the response
        response_text = self._clean_ai_response(response)
        parsed = json.loads(response_text)

        # Validate and extract components
        self._validate_ai_response(parsed)

        consent = UserConsentAnalysis(**parsed["consent_analysis"])
        preferences = TravelPreferences(**parsed["preference_extraction"])
        decision = PlanningDecision(**parsed["planning_decision"])

        print(
            f"🧠 AI ANALYSIS: Consent={consent.has_implicit_consent}, Intent={consent.user_intent}, Action={decision.action}"
        )
        return consent, preferences, decision

    def _build_analysis_prompt(
        self, user_input: str, session: TripPlanningSession
    ) -> str:
        """Build the analysis prompt for AI"""
        current_budget = (
            session.user_preferences.budget_range.value
            if session.user_preferences
            else "Not provided"
        )
        current_interests = (
            session.user_preferences.interests
            if session.user_preferences and session.user_preferences.interests
            else []
        )

        return f"""
        You are an expert travel planning assistant analyzing user communication to understand their intent and extract travel preferences.
        
        Current Context:
        - Destination: {session.target_location}
        - Group size: {len(session.group_members) if session.group_members else 0}
        - Current budget: {current_budget}
        - Current interests: {current_interests if current_interests else "None"}
        - User's message: "{user_input}"
        
        Analyze the user's message and return ONLY a JSON object with this exact structure:
        
        {{
            "consent_analysis": {{
                "has_implicit_consent": true/false,
                "consent_type": "implicit" or "explicit" or null,
                "user_intent": "provide_budget" or "provide_interests" or "give_consent" or "ask_question" or "other",
                "confidence": 0.0-1.0
            }},
            "preference_extraction": {{
                "budget_tier": "budget_friendly" or "moderate" or "premium" or null,
                "interests": ["outdoor", "food", "cultural", "nightlife", "shopping", "wellness"],
                "specific_requirements": []
            }},
            "planning_decision": {{
                "action": "generate_itinerary" or "ask_for_budget" or "ask_for_interests" or "ask_for_clarification",
                "reason": "explanation of decision",
                "response_message": "what to say to user"
            }}
        }}
        
        Guidelines for consent detection:
        - "up to you", "choose for me", "decide", "whatever" = clear implicit consent
        - "I trust you", "surprise me", "go ahead" = implicit consent
        - Misspellings like "chooose" should still be recognized
        - "no, you choose" or similar = implicit consent
        - Budget amounts with currency (200k, 300k VND, etc.) = preference info
        - Activity mentions (indoor, outdoor, food, etc.) = interest info
        - Location mentions without explicit consent = asking for clarification
        
        Return ONLY the JSON object, no other text.
        """

    def _clean_ai_response(self, response: str) -> str:
        """Clean AI response by removing markdown formatting"""
        response_text = response.strip()

        if response_text.startswith("```json"):
            response_text = (
                response_text.replace("```json", "").replace("```", "").strip()
            )
        elif response_text.startswith("```"):
            response_text = response_text.replace("```", "").strip()

        return response_text

    def _validate_ai_response(self, parsed: dict) -> None:
        """Validate AI response structure"""
        required_sections = [
            "consent_analysis",
            "preference_extraction",
            "planning_decision",
        ]
        if not all(key in parsed for key in required_sections):
            raise ValueError("Missing required sections in AI response")

        consent_data = parsed["consent_analysis"]
        required_fields = ["has_implicit_consent", "user_intent", "confidence"]
        if not all(key in consent_data for key in required_fields):
            raise ValueError("Missing required fields in consent_analysis")

    def _analyze_with_fallback(
        self, user_input: str
    ) -> tuple[UserConsentAnalysis, TravelPreferences, PlanningDecision]:
        """Fallback analysis using pattern matching"""
        user_lower = user_input.lower()

        # Analyze consent and intent
        has_consent, user_intent = self._analyze_consent_fallback(user_lower)

        # Extract preferences
        budget_tier, interests = self._extract_preferences_structured_fallback(
            user_lower
        )

        # Make planning decision
        action, response_msg = self._make_planning_decision_fallback(
            has_consent, user_intent, budget_tier, interests
        )

        from typing import cast

        # Create structured objects
        consent = UserConsentAnalysis(
            has_implicit_consent=has_consent,
            consent_type="implicit" if has_consent else None,
            user_intent=user_intent,
            confidence=0.8 if has_consent else 0.3,
        )

        preferences = TravelPreferences(
            budget_tier=cast(
                Optional[Literal["budget_friendly", "moderate", "premium"]], budget_tier
            ),
            interests=cast(
                List[
                    Literal[
                        "outdoor",
                        "food",
                        "cultural",
                        "nightlife",
                        "shopping",
                        "wellness",
                    ]
                ],
                interests or [],
            ),
            specific_requirements=[],
        )

        decision = PlanningDecision(
            action=cast(
                Literal[
                    "generate_itinerary",
                    "ask_for_budget",
                    "ask_for_interests",
                    "ask_for_clarification",
                ],
                action,
            ),
            reason=f"Fallback analysis: consent={has_consent}, intent={user_intent}",
            response_message=response_msg,
        )

        print(
            f"🔍 FALLBACK ANALYSIS: {consent.has_implicit_consent}, {user_intent}, {action}"
        )
        return consent, preferences, decision

    def _analyze_consent_fallback(self, user_lower: str) -> tuple[bool, str]:
        """Analyze consent and intent using fallback logic"""
        consent_keywords = self.CONSENT_PHRASES + ["sure", "sounds good", "i trust you"]
        has_consent = any(keyword in user_lower for keyword in consent_keywords)

        if has_consent:
            return True, "give_consent"
        elif any(
            word in user_lower
            for word in ["budget", "cost", "money", "vnd", "usd", "200k", "300k"]
        ):
            return False, "provide_budget"
        elif any(
            word in user_lower
            for word in [
                "food",
                "outdoor",
                "cultural",
                "nightlife",
                "shopping",
                "wellness",
            ]
        ):
            return False, "provide_interests"
        else:
            return False, "other"

    def _extract_preferences_structured_fallback(
        self, user_lower: str
    ) -> tuple[Optional[str], List[str]]:
        """Extract preferences using structured fallback logic"""
        # Extract budget
        budget_tier = None
        if any(phrase in user_lower for phrase in ["200k", "300k", "budget"]):
            budget_tier = "budget_friendly"
        elif any(phrase in user_lower for phrase in self.CONSENT_PHRASES[:2]):
            budget_tier = "moderate"
        elif any(phrase in user_lower for phrase in ["luxury", "premium", "expensive"]):
            budget_tier = "premium"

        # Extract interests
        interests = []
        if any(word in user_lower for word in ["food", "eat", "dining"]):
            interests.append("food")
        if any(word in user_lower for word in ["hang out", "friends", "social"]):
            interests.append("nightlife")

        return budget_tier, interests

    def _make_planning_decision_fallback(
        self,
        has_consent: bool,
        user_intent: str,
        budget_tier: Optional[str],
        interests: List[str],
    ) -> tuple[str, str]:
        """Make planning decision using fallback logic"""
        if has_consent:
            return (
                "generate_itinerary",
                "Perfect! I'll create a wonderful itinerary for you.",
            )
        elif user_intent == "provide_location":
            return (
                "ask_for_budget",
                "Thu Duc District sounds great! What's your budget range for this hangout - budget-friendly, moderate, or premium?",
            )
        elif budget_tier and interests:
            return (
                "generate_itinerary",
                "Perfect! I have your preferences. Let me create an itinerary for you.",
            )
        elif budget_tier:
            return (
                "ask_for_interests",
                "Great budget choice! What activities interest you most?",
            )
        else:
            return (
                "ask_for_clarification",
                "Great! What's your budget range and what activities interest you most?",
            )

    # Multi-user interface methods
    def create_user_session(self, user_id: Optional[str] = None) -> str:
        """Create a new user session and return the user_id"""
        return self.user_manager.create_user_session(user_id)

    def send_message(self, user_id: str, message: str) -> str:
        """Send a message from a specific user and get response"""
        user_session = self.user_manager.get_user_session(user_id)
        if not user_session:
            raise ValueError(f"No session found for user {user_id}")

        thread_id = user_session.thread_id
        current_stage = user_session.session.planning_stage

        # Create input with user message
        input_data = {
            "messages": [HumanMessage(content=message)],
            "session": user_session.session,
            "current_stage": current_stage,
            "extracted_info": {},
        }

        # Configure thread for this user
        config = {"configurable": {"thread_id": thread_id}}

        # Run the graph with the user's thread - start from appropriate node
        result = self.graph.invoke(input_data, config=config)  # type: ignore

        # Update the user's session with any changes
        if "session" in result:
            self.user_manager.update_session(user_id, result["session"])

        # Return the AI's response
        if result.get("messages"):
            return str(result["messages"][-1].content)
        return "I'm sorry, I couldn't process that message."

    def get_user_session_info(self, user_id: str) -> Optional[Dict]:
        """Get information about a user's session"""
        user_session = self.user_manager.get_user_session(user_id)
        if not user_session:
            return None

        return {
            "user_id": user_session.user_id,
            "thread_id": user_session.thread_id,
            "created_at": user_session.created_at,
            "planning_stage": user_session.session.planning_stage.value,
            "target_location": user_session.session.target_location,
            "group_size": (
                len(user_session.session.group_members)
                if user_session.session.group_members
                else 0
            ),
            "has_preferences": user_session.session.user_preferences is not None,
        }

    def list_active_users(self) -> List[str]:
        """List all active user IDs"""
        return self.user_manager.list_active_sessions()

    def remove_user_session(self, user_id: str) -> bool:
        """Remove a user session"""
        return self.user_manager.remove_user_session(user_id)

    # Legacy single-user method for backward compatibility
    def start_conversation(self) -> str:
        """Start a conversation (legacy method - creates a new user session)"""
        user_id = self.create_user_session()
        return f"Session created with ID: {user_id}. " + self.WELCOME_MESSAGE

    def send_message_legacy(self, message: str, user_id: Optional[str] = None) -> str:
        """Send message (legacy method - uses first available session if user_id not provided)"""
        if user_id is None:
            active_users = self.list_active_users()
            if not active_users:
                user_id = self.create_user_session()
            else:
                user_id = active_users[0]

        return self.send_message(user_id, message)

    def draw_graph(self, filename: str = "trip_planner_workflow") -> None:
        """Draw the workflow graph to a file"""
        import os
        import subprocess
        import sys

        try:
            # Generate the mermaid PNG
            png_data = self.graph.get_graph().draw_mermaid_png()

            # Save to file
            output_file = "{}.png".format(filename)
            with open(output_file, "wb") as f:
                f.write(png_data)

            print(f"Graph diagram saved as: {output_file}")

        except Exception as e:
            print(f"Error generating diagram: {e}")
            print("This requires graphviz and other optional dependencies.")
            print(
                "Install with: pip install pygraphviz or pip install 'langgraph[drawing]'"
            )

    def check_stage_progression(self, state: AgentState) -> str:
        """Check if we should continue routing or end the conversation"""
        session = state.get("session", TripPlanningSession())

        # If completed, end the conversation
        if session.planning_stage == PlanningStage.COMPLETED:
            return "end"

        # Otherwise, continue to routing for next stage
        return "continue"
