#!/usr/bin/env python3
"""
Main entry point for the LegalizeAI RAG system.
This script starts the FastAPI web server.
"""

import uvicorn
import os
import sys

# Ensure the 'api' directory is in the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    """
    Main entry point to start the Legalize AI Web Server.
    """
    print("\n" + "="*80)
    print("⚖️  LegalizeAI - Online Legal Assistant")
    print("="*80)
    print("\n🚀 Starting Web Server...")
    print("🌍 Access the application at: http://127.0.0.1:8000")
    print("💡 To deploy to Vercel, push these changes to your GitHub repo.\n")
    print("💡 Press Ctrl+C to stop the server.\n")
    
    try:
        uvicorn.run("api.index:app", host="127.0.0.1", port=8000, reload=True)
    except KeyboardInterrupt:
        print("\n👋 Server stopped. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error starting server: {e}")

if __name__ == "__main__":
    main()