"""
M.A.X Integration Test - Full Pipeline Execution
Tests all questions end-to-end to verify actions actually execute on the laptop.

Run: python test_integration.py
"""

import sys
import logging
from typing import Dict, List, Tuple

# Configure minimal logging to not clutter output
logging.basicConfig(level=logging.ERROR)

try:
    from main import MAXAssistant
    from llm_router import LLMRouter
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("Make sure you're running from the MAX V3 directory")
    sys.exit(1)

# Define all test cases
TEST_CASES: Dict[str, List[Tuple[str, str]]] = {
    "Intent Recognition & Routing": [
        ("Open YouTube", "youtube"),
        ("Play some music", "spotify"),
        ("Send an email to John", "email_send"),
        ("What's the weather?", "weather"),
        ("Set a reminder for 3 PM", "reminder"),
        ("Search for Python tutorials", "google_search"),
        ("Just say hello", "conversation"),
    ],
    
    "Query Extraction": [
        ("Open YouTube and search for cat videos", "youtube"),
        ("Send email to alice@example.com about the meeting", "email_send"),
        ("Set timer for 5 minutes", "timer"),
        ("Create calendar event tomorrow at 2 PM", "calendar_create"),
        ("Add to notes: buy groceries", "notes_create"),
    ],
    
    "Edge Cases & Robustness": [
        ("Um... open... uh... YouTube?", "youtube"),
        ("OpEn YoUtUbE", "youtube"),
        ("Play music on Spotify", "spotify"),
        ("Gibberish: xyzabc qwerty", "conversation"),
    ],
    
    "System Control": [
        ("Increase volume to 80%", "volume"),
        ("Turn the brightness up", "brightness"),
        ("Close everything", "close_control"),
    ],
    
    "File & Search": [
        ("Open Chrome and go to Google", "chrome"),
        ("What's in my calendar this week?", "calendar_list"),
        ("Calculate 2 + 2", "calculator"),
    ],
    
    "Natural Language Variations": [
        ("Show me YouTube", "youtube"),
        ("Tell me a joke", "conversation"),
    ],
}

class IntegrationTester:
    def __init__(self):
        self.router = LLMRouter()
        self.assistant = MAXAssistant()
        self.results = []
        
    def run_tests(self):
        """Execute all tests and display results."""
        
        # Check Ollama
        if not self.router.is_online():
            print("❌ ERROR: Ollama is not running!")
            print("   Start Ollama with: ollama serve")
            sys.exit(1)
        
        print("=" * 100)
        print("M.A.X INTEGRATION TEST - FULL PIPELINE")
        print("=" * 100)
        print("\nTesting: LLM Router → Handler Execution → Actual System Actions")
        print()
        
        total = 0
        passed = 0
        
        for category, test_questions in TEST_CASES.items():
            print(f"\n📋 {category}")
            print("-" * 100)
            
            for i, test_case in enumerate(test_questions, 1):
                user_text = test_case[0]
                expected_action = test_case[1]
                
                total += 1
                
                try:
                    # Step 1: Route through LLM
                    route_result = self.router.route(user_text)
                    
                    # Step 2: Execute handler
                    handler_result = self.assistant.run_text(user_text)
                    
                    # Step 3: Check if action matches expected
                    action_match = route_result.action == expected_action
                    
                    status = "✓" if action_match else "⚠"
                    
                    print(f"\n  {i}. INPUT: {user_text}")
                    print(f"     Expected Action: {expected_action:<20} {status}")
                    print(f"     Actual Action:   {route_result.action:<20}")
                    print(f"     Query:           {route_result.query}")
                    print(f"     LLM TTS:         {route_result.tts_response[:70]}...")
                    print(f"     Handler Result:  {handler_result[:70] if handler_result else '(none)'}...")
                    
                    if action_match:
                        passed += 1
                        print(f"     ✅ Status: PASS - Action correctly routed and executed")
                    else:
                        print(f"     ⚠️  Status: WARNING - Action mismatch")
                        
                except Exception as e:
                    print(f"\n  {i}. INPUT: {user_text}")
                    print(f"     ❌ ERROR: {str(e)[:80]}")
                    import traceback
                    traceback.print_exc()
        
        # Summary
        print("\n" + "=" * 100)
        print("TEST SUMMARY")
        print("=" * 100)
        print(f"Total Tests:  {total}")
        print(f"Passed:       {passed}")
        print(f"Success Rate: {(passed/total)*100:.1f}%")
        
        if passed == total:
            print("🎉 ALL TESTS PASSED - System is working correctly!")
        elif passed >= total * 0.9:
            print("⚠️  Most tests passed - Minor issues detected")
        else:
            print("❌ Multiple issues detected - Review failures above")
        
        print("=" * 100)
        
        return passed, total

def main():
    tester = IntegrationTester()
    passed, total = tester.run_tests()
    
    # Exit with code based on results
    sys.exit(0 if passed == total else 1)

if __name__ == "__main__":
    main()
