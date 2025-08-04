#!/usr/bin/env python3
"""
Debug script to test different Qdrant authentication methods
"""

from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv

load_dotenv()

# Configuration
QDRANT_URL = "https://350dc263-8af2-4471-a8d5-48faba73cce4.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.GDKxyHHc5YujQhrzECbp0zEM0l6MDBt0nBbbMYq3ZIg"

def test_different_auth_methods():
    """Test different authentication methods"""
    
    print("=== Testing Different Authentication Methods ===\n")
    
    # Method 1: With API key
    print("1. Testing with API key...")
    try:
        client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        collections = client.get_collections()
        print("✓ Success with API key")
        print(f"Found {len(collections.collections)} collections")
    except Exception as e:
        print(f"✗ Failed with API key: {e}")
    
    # Method 2: Without API key (if it's a public instance)
    print("\n2. Testing without API key...")
    try:
        client = QdrantClient(url=QDRANT_URL)
        collections = client.get_collections()
        print("✓ Success without API key")
        print(f"Found {len(collections.collections)} collections")
    except Exception as e:
        print(f"✗ Failed without API key: {e}")
    
    # Method 3: Check if API key is in environment variables
    print("\n3. Testing with environment variable...")
    env_api_key = os.getenv("QDRANT_API_KEY")
    if env_api_key:
        try:
            client = QdrantClient(url=QDRANT_URL, api_key=env_api_key)
            collections = client.get_collections()
            print("✓ Success with environment API key")
            print(f"Found {len(collections.collections)} collections")
        except Exception as e:
            print(f"✗ Failed with environment API key: {e}")
    else:
        print("No QDRANT_API_KEY found in environment variables")
    
    # Method 4: Test with different URL format
    print("\n4. Testing with different URL format...")
    try:
        # Try without https://
        alt_url = QDRANT_URL.replace("https://", "")
        client = QdrantClient(url=alt_url, api_key=QDRANT_API_KEY)
        collections = client.get_collections()
        print("✓ Success with alternative URL format")
        print(f"Found {len(collections.collections)} collections")
    except Exception as e:
        print(f"✗ Failed with alternative URL format: {e}")

def check_api_key_format():
    """Check if the API key format looks correct"""
    print("\n=== API Key Analysis ===")
    print(f"API Key length: {len(QDRANT_API_KEY)}")
    print(f"API Key starts with: {QDRANT_API_KEY[:10]}...")
    print(f"API Key ends with: {QDRANT_API_KEY[-10:]}...")
    
    # Check if it looks like a JWT token
    if QDRANT_API_KEY.count('.') == 2:
        print("✓ API Key appears to be in JWT format")
    else:
        print("✗ API Key doesn't appear to be in JWT format")

if __name__ == "__main__":
    check_api_key_format()
    test_different_auth_methods() 