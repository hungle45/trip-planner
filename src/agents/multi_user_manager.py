"""
Multi-user session manager for the trip planner agent
"""

from typing import Dict, Optional, List
from uuid import uuid4
from datetime import datetime
from src.models.trip_models import TripPlanningSession
from langgraph.checkpoint.memory import MemorySaver
from dataclasses import dataclass


@dataclass
class UserSession:
    """User session container"""

    user_id: str
    thread_id: str
    session: TripPlanningSession
    created_at: str


class MultiUserManager:
    """Manages multiple user sessions with isolated state"""

    def __init__(self):
        self.sessions: Dict[str, UserSession] = {}
        self.checkpointer = MemorySaver()

    def create_user_session(self, user_id: Optional[str] = None) -> str:
        """Create a new user session and return the user_id"""
        if user_id is None:
            user_id = str(uuid4())

        # Create unique thread ID for this user
        thread_id = f"thread_{user_id}_{uuid4().hex[:8]}"

        # Create new session
        session = TripPlanningSession()

        # Store user session
        user_session = UserSession(
            user_id=user_id,
            thread_id=thread_id,
            session=session,
            created_at=str(datetime.now()),
        )

        self.sessions[user_id] = user_session
        return user_id

    def get_user_session(self, user_id: str) -> Optional[UserSession]:
        """Get user session by user_id"""
        return self.sessions.get(user_id)

    def get_thread_id(self, user_id: str) -> Optional[str]:
        """Get thread ID for a user"""
        user_session = self.get_user_session(user_id)
        return user_session.thread_id if user_session else None

    def update_session(self, user_id: str, session: TripPlanningSession):
        """Update the session for a user"""
        if user_id in self.sessions:
            self.sessions[user_id].session = session

    def remove_user_session(self, user_id: str) -> bool:
        """Remove a user session"""
        if user_id in self.sessions:
            del self.sessions[user_id]
            return True
        return False

    def list_active_sessions(self) -> List[str]:
        """List all active user IDs"""
        return list(self.sessions.keys())

    def get_checkpointer(self):
        """Get the checkpointer instance"""
        return self.checkpointer
