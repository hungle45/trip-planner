import os
from dotenv import load_dotenv
from src.agents.trip_planner_agents import TripPlannerAgent
from src.utils.openrouter_client import OpenRouterClient

# Load environment variables
load_dotenv()


def main():
    """Main application entry point with multi-user support"""
    print("🎯 Weekend Trip Planner Starting...")
    print("💡 This version supports multiple users with isolated sessions!")

    # Initialize OpenRouter client
    try:
        openrouter_client = OpenRouterClient()
    except ValueError as e:
        print(f"❌ {e}")
        print("Please add your OPENROUTER_API_KEY to the .env file")
        return

    # Test connection
    if not openrouter_client.test_connection():
        print("❌ Failed to connect to OpenRouter API")
        return

    print("✅ Connected to OpenRouter API")

    # Initialize trip planner agent
    planner = TripPlannerAgent(openrouter_client)

    # Show multi-user options
    print("\n🔧 Multi-User Options:")
    print("1. Interactive single-user mode (default)")
    print("2. Multi-user demo mode")
    print("3. Session management mode")

    mode = input("\nSelect mode (1-3, default=1): ").strip()

    if mode == "2":
        multi_user_demo(planner)
    elif mode == "3":
        session_management_mode(planner)
    else:
        interactive_single_user_mode(planner)


def interactive_single_user_mode(planner):
    """Single user interactive mode (legacy compatible)"""
    print("\n🎯 Starting interactive single-user session...")

    # Create a user session
    user_id = planner.create_user_session()
    print(f"📝 Created session: {user_id}")

    # Start conversation
    print(f"\n🤖 {planner.WELCOME_MESSAGE}")

    # Interactive loop
    while True:
        try:
            user_input = input("\n👤 You: ").strip()

            if user_input.lower() in ["quit", "exit", "bye"]:
                print("👋 Thanks for using the trip planner! Have a great trip!")
                break

            if user_input.lower() == "status":
                info = planner.get_user_session_info(user_id)
                print(f"📊 Session Status: {info}")
                continue

            if not user_input:
                continue

            # Get agent response
            response = planner.send_message(user_id, user_input)
            print(f"\n🤖 {response}")

        except KeyboardInterrupt:
            print("\n\n👋 Session ended. Thanks for using the trip planner!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def multi_user_demo(planner):
    """Demonstrate multi-user functionality"""
    print("\n🎯 Multi-User Demo Mode")
    print("This will simulate multiple users interacting simultaneously\n")

    # Create multiple user sessions
    user1_id = planner.create_user_session("alice")
    user2_id = planner.create_user_session("bob")

    print(f"👥 Created sessions for Alice ({user1_id}) and Bob ({user2_id})")

    # Simulate conversations
    conversations = [
        ("alice", user1_id, "I want to plan a romantic trip to Paris"),
        ("bob", user2_id, "I'm looking for an adventure trip with friends"),
        ("alice", user1_id, "It's just me and my partner, 2 people"),
        ("bob", user2_id, "We're a group of 4 friends"),
        (
            "alice",
            user1_id,
            "We prefer moderate budget and love food and cultural activities",
        ),
        (
            "bob",
            user2_id,
            "Budget-friendly please, we love outdoor activities and nightlife",
        ),
    ]

    for user_name, user_id, message in conversations:
        print(f"\n👤 {user_name}: {message}")
        try:
            response = planner.send_message(user_id, message)
            print(f"🤖 Agent (to {user_name}): {response}")
        except Exception as e:
            print(f"❌ Error for {user_name}: {e}")

    # Show session status for both users
    print("\n📊 Final Session Status:")
    for name, user_id in [("Alice", user1_id), ("Bob", user2_id)]:
        info = planner.get_user_session_info(user_id)
        print(f"\n{name}: {info}")

    print(f"\n🔍 Active sessions: {planner.list_active_users()}")


def session_management_mode(planner):
    """Session management and testing mode"""
    print("\n🎯 Session Management Mode")

    while True:
        print("\n🔧 Session Commands:")
        print("1. Create new session")
        print("2. List active sessions")
        print("3. Send message to session")
        print("4. Get session info")
        print("5. Remove session")
        print("6. Quit")

        choice = input("\nSelect option (1-6): ").strip()

        if choice == "1":
            user_id = input(
                "Enter user ID (or press Enter for auto-generated): "
            ).strip()
            if not user_id:
                user_id = None
            session_id = planner.create_user_session(user_id)
            print(f"✅ Created session: {session_id}")

        elif choice == "2":
            sessions = planner.list_active_users()
            print(f"📋 Active sessions: {sessions}")

        elif choice == "3":
            user_id = input("Enter user ID: ").strip()
            if not user_id:
                print("❌ User ID required")
                continue
            message = input("Enter message: ").strip()
            if not message:
                print("❌ Message required")
                continue
            try:
                response = planner.send_message(user_id, message)
                print(f"🤖 Response: {response}")
            except Exception as e:
                print(f"❌ Error: {e}")

        elif choice == "4":
            user_id = input("Enter user ID: ").strip()
            if not user_id:
                print("❌ User ID required")
                continue
            info = planner.get_user_session_info(user_id)
            if info:
                print(f"📊 Session info: {info}")
            else:
                print("❌ Session not found")

        elif choice == "5":
            user_id = input("Enter user ID to remove: ").strip()
            if not user_id:
                print("❌ User ID required")
                continue
            success = planner.remove_user_session(user_id)
            print(f"{'✅ Removed' if success else '❌ Not found'}: {user_id}")

        elif choice == "6":
            break
        else:
            print("❌ Invalid option")


if __name__ == "__main__":
    main()
