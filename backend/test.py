import redis
import os
from dotenv import load_dotenv

load_dotenv()

def test_redis_connection():
    try:
        redis_host = os.environ.get('REDIS_HOST')
        redis_port = os.environ.get('REDIS_PORT')
        redis_password = os.environ.get('REDIS_PASSWORD')
        
        client = redis.Redis(
            host=redis_host,
            port=int(redis_port),
            password=redis_password,
            ssl=True,
            ssl_cert_reqs=None,
            decode_responses=True
        )
        
        # Test connection
        result = client.ping()
        print(f"Redis connection successful: {result}")
        
        # Test basic operations
        client.set('test_key', 'test_value')
        value = client.get('test_key')
        print(f"Test value: {value}")
        
        return True
        
    except Exception as e:
        print(f"Redis connection failed: {e}")
        return False

if __name__ == "__main__":
    test_redis_connection()