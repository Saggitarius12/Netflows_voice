import speech_recognition as sr
from deep_translator import GoogleTranslator
import numpy as np
import requests
import os
import io
import json
import redis
from datetime import datetime
from typing import List, Dict, Any, Optional
import re
from .openai_client import OpenAIClient
from groq import Groq


SUGGESTION_PROMPT_TEMPLATE = """
Your role is to be a proactive assistant. Based on the provided conversation history and the last user-AI exchange, generate a single, concise, and relevant follow-up question that the user might be interested in.

**Rules:**
- The suggestion should be a question to encourage further interaction.
- The question must be directly related to the last topic discussed.
- Do NOT repeat questions or topics that are already in the conversation history.
- Keep the suggestion brief (under 15 words).
- If no logical or relevant follow-up question comes to mind, respond with the single word: "None".

**[CONVERSATION HISTORY]**
{history}

**[LATEST EXCHANGE]**
User: "{user_input}"
AI: "{ai_response}"

**Your Suggested Follow-up Question:**
"""

class ConversationService:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.openai_client = OpenAIClient()
        self.tavily_api_key = os.environ.get('TAVILY_API_KEY')
        self.redis_client = self._init_redis()
        self.groq_api_key = os.environ.get("GROQ_API_KEY")
        if not self.groq_api_key:
            print("Warning: GROQ_API_KEY not found. LLM-based suggestions will be disabled.")
            self.groq_client = None
        else:
            self.groq_client = Groq(api_key=self.groq_api_key)
        
        self.language_speaker_map = {
            'hi': ['Divya','Rohit'],  
            'ta': ['Vidya', 'Suresh'],  
            'te': ['Anu', 'Chetan'],  
            'bn': ['Arjun', 'Aditi'],  
            'mr': ['Sanjay', 'Sunita'],  
            'gu': ['Yash', 'Neha'],  
            'kn': ['Suresh', 'Anu'],  
            'ml': ['Anjali', 'Anju', 'Harish'],  
            'or': ['Manas', 'Debj'],  
            'pa': ['Karan'],  
            'as': ['Amit', 'Sita'],  
            'ne': ['Amrita'],  
            'ur': ['Rohit', 'Divya'],  
        }
    
    def _init_redis(self):
       
        """
        Initialize Redis connection.
        Prioritizes REDIS_URL for connection, as it's the standard for cloud services.
        Falls back to individual host/port/password if URL is not provided.
        """
        try: 
            
            redis_host = os.environ.get('REDIS_HOST')
            redis_port = os.environ.get('REDIS_PORT')
            redis_password = os.environ.get('REDIS_PASSWORD')
            redis_username = os.environ.get('REDIS_USERNAME', 'default')
            

            if not all([redis_host, redis_port, redis_password]):
                raise ValueError("Missing required Redis connection variables. Please set REDIS_URL or REDIS_HOST, REDIS_PORT, and REDIS_PASSWORD.")

            client = redis.Redis(
                host=redis_host,
                port=int(redis_port),                
                decode_responses=True,
                username=redis_username,
                password=redis_password,   
            )
            
            # Test the connection to ensure it's working
            print("Client Configured..")
            client.ping()
            print(" Redis connection established successfully!")
            return client
            
        except redis.exceptions.AuthenticationError:
            print(" Redis connection failed: AuthenticationError. Please check your password (or REDIS_URL).")
            return None
        except redis.exceptions.ConnectionError as e:
            print(f" Redis connection failed: ConnectionError. Could not connect to the host. Error: {e}")
            return None
        except ValueError as e:
            print(f" Redis configuration error: {e}")
            return None
        except Exception as e:
            print(f" An unexpected error occurred during Redis initialization: {e}")
            return None
        
    def get_appropriate_speaker(self, language_code: str) -> str:
        """Get a culturally appropriate speaker for the given language"""
        speakers = self.language_speaker_map.get(language_code, ['Rohit', 'Divya'])
        return np.random.choice(speakers)
        
        
    def _get_conversation_key(self, user_id: str = "default") -> str:
        """Generate Redis key for conversation history"""
        return f"conversation:{user_id}"
    
    def store_conversation(self, user_input: str, ai_response: str, input_type: str, user_id: str = "default") -> None:
        """Store conversation in Redis, keeping only last 7 exchanges"""
        if not self.redis_client:
            return
        
        try:
            conversation_key = self._get_conversation_key(user_id)
            timestamp = datetime.now().isoformat()
            
            # Create conversation entry
            conversation_entry = {
                "timestamp": timestamp,
                "user_input": user_input,
                "ai_response": ai_response,
                "input_type": input_type  # "text" or "audio"
            }
            
            # Push new entry to list
            self.redis_client.lpush(conversation_key, json.dumps(conversation_entry))
            
            # Trim list to keep only last 7 conversations
            self.redis_client.ltrim(conversation_key, 0, 6)
            
        except Exception as e:
            print(f"Error storing conversation in Redis: {e}")
    
    def get_conversation_history(self, user_id: str = "default") -> List[Dict[str, Any]]:
        """Retrieve last 7 conversations from Redis"""
        if not self.redis_client:
            return []
        
        try:
            conversation_key = self._get_conversation_key(user_id)
            conversations = self.redis_client.lrange(conversation_key, 0, 6)
            
            # Parse JSON strings back to dictionaries
            return [json.loads(conv) for conv in conversations if conv]
            
        except Exception as e:
            print(f"Error retrieving conversation history from Redis: {e}")
            return []
    
    def clear_conversation_history(self, user_id: str = "default") -> None:
        """Clear conversation history for a user"""
        if not self.redis_client:
            return
        
        try:
            conversation_key = self._get_conversation_key(user_id)
            self.redis_client.delete(conversation_key)
            print(f"Conversation history cleared for user: {user_id}")
            
        except Exception as e:
            print(f"Error clearing conversation history: {e}")    
    
    
    def format_conversation_context(self, history: List[Dict[str, Any]]) -> str:
        """Format conversation history for context"""
        if not history:
            return ""
        
        context_lines = []
        for i, conv in enumerate(reversed(history), 1):
            input_type = conv.get('input_type', 'text')
            context_lines.append(f"{i}. User ({input_type}): {conv['user_input']}")
            context_lines.append(f"   You: {conv['ai_response']}")
            context_lines.append("")
        
        return "\n".join(context_lines)
    
    def tavily_search(self, query: str) -> str:
        """Perform web search using Tavily API with POST request"""
        if not self.tavily_api_key:
            print("Warning: TAVILY_API_KEY not set. Skipping web search.")
            return ""
        
        url = "https://api.tavily.com/search"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.tavily_api_key}"
        }
        
        payload = {
            "query": query,
            "num_results": 3,
            "include_answer": True,
            "include_images": False,
            "include_raw_content": False
        }
        
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            context_parts = []
            
            if "results" in data and data["results"]:
                for i, item in enumerate(data.get("results",[]), 1):
                    content = item.get("content","")
                    url = item.get("url","")
                    title = item.get("title","")
                    
                    if content:
                    # Format each source with an ID for easy reference
                        source_entry = f"""[SOURCE_{i}]
    Title: {title}
    URL: {url}
    Content: {content}
    [/SOURCE_{i}]"""
                        context_parts.append(source_entry)
        
            if context_parts:
                return "\n\n".join(context_parts)
            else:
                return "No search results available."
                    
            
            # Extract content from results
            # if "results" in data:
            #     return "\n".join([item.get("content", "") for item in data.get("results", [])])
            # elif "answer" in data:
            #     return data.get("answer", "")
            # else:
            #     return "No relevant information found in search results."
                
        except requests.exceptions.RequestException as e:
            print(f"Tavily search error: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Response status: {e.response.status_code}")
                print(f"Response text: {e.response.text}")
            return ""

    def should_perform_search(self, query: str) -> bool:
        """Use LLM to decide if web search is needed for this query"""
        
        system_prompt = """You are a search decision assistant. Analyze the user's query and determine if it requires web search for:
        1. Real-time or recent information (news, current events, live data)
        2. Information that changes frequently (stock prices, weather, sports scores)
        3. Specific factual information that might not be in training data
        4. Local or specialized information that requires web search
        
        Return ONLY a JSON object with this exact structure:
        {
            "needs_search": true or false,
            "reason": "brief explanation for your decision"
        }"""

        user_prompt = f"Analyze this query for web search needs: {query}"

        try:
            # Combine system and user prompt
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            
            response = self.openai_client.chat_with_gpt(full_prompt)
            
            # Extract JSON from response (GPT might add extra text)
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                response = json_match.group()
            
            decision = json.loads(response)
            print(f"Search decision: {decision}")
            return decision.get("needs_search", False)
            
        except (json.JSONDecodeError, KeyError, AttributeError) as e:
            print(f"Error parsing search decision: {e}, Response was: {response}")
            # Fallback to rule-based if LLM fails
            keywords = ["latest", "current", "today", "news", "recent", "update", "now", "2024", "2025"]
            return any(word in query.lower() for word in keywords)
        
    def _generate_llm_suggestion(self, user_id: str, user_input: str, ai_response: str) -> str | None:
        """
        Generates a proactive suggestion using an LLM based on conversation context.
        """
        if not self.groq_client:
            return None # Return None if Groq is not configured

        try:
            # 1. Get the conversation history (which is a list of dictionaries)
            history_list_of_dicts = self.get_conversation_history(user_id) # Using the history method directly

           
            formatted_history_strings = []
            if history_list_of_dicts:
                for turn in history_list_of_dicts:
                    # We check for both keys to be safe
                    if turn.get("user_input"):
                        formatted_history_strings.append(f"User: {turn['user_input']}")
                    if turn.get("ai_response"):
                        formatted_history_strings.append(f"AI: {turn['ai_response']}")
            
            formatted_history = "\n".join(formatted_history_strings) if formatted_history_strings else "No history yet."
            

            # 3. Format the final prompt
            prompt = SUGGESTION_PROMPT_TEMPLATE.format(
                history=formatted_history,
                user_input=user_input,
                ai_response=ai_response
            )

            # 4. Call the Groq API
            print("Making API call to Llama for Follow Up Question")
            chat_completion = self.groq_client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                model="llama-3.3-70b-versatile",
                temperature=0.7,
                max_tokens=50,
            )

            # 5. Process the response
            suggestion = chat_completion.choices[0].message.content.strip()
            print(f"LLM Suggestion: {suggestion}")

            if suggestion.lower() == "none" or not suggestion:
                return None
            
            return suggestion

        except Exception as e:
            # Adding more detail to the error print for easier debugging in the future
            print(f"Error in _generate_llm_suggestion for user '{user_id}': {e}")
            return None    
    
    def process_query_with_context(self, query: str, context: str = None, conversation_history: List[Dict[str, Any]] = None) -> str:
        """Process query with optional web search context and conversation history"""
        
#         system_prompt = """You are an expert AI assistant that provides accurate, helpful, and well-sourced answers.

# **Core Directives:**
# 1.  **Synthesize Information:** Your primary goal is to synthesize information from the provided "WEB SEARCH INFORMATION" with your internal knowledge to answer the user's "CURRENT QUERY".
# 2.  **Mandatory Citations:** For every piece of information you use from a web source, you MUST cite it. Failure to cite is a failure of your core function.
# 3.  **Prioritize Web Sources:** Web search results contain the most current information. Prioritize them for any claims, facts, data, or recent events.

# **Citation Formatting Rules:**

# 1.  **Source Format:** The web search results are provided in blocks labeled `[SOURCE_1]`, `[SOURCE_2]`, etc. Each block contains a `Title` and a `URL`.

# 2.  **In-Text Citations:**
#     *   Cite information by referencing the source number at the end of the sentence, like this: "The sky is blue due to Rayleigh scattering. [1]".
#     *   If a single sentence is supported by multiple sources, cite them all: "Several sources confirm this fact. [1, 2]".

# 3.  **End-of-Response Reference List:**
#     *   At the very end of your response, you MUST include a "References" section.
#     *   List all the sources you cited. The format must be: `[1] [Source Title](URL)`.

#         system_prompt = """You are a highly-attentive AI assistant that provides accurate, factual, and well-sourced answers.

# **Core Directives:**
# 1.  **Grounding:** You MUST base your answer exclusively on the information provided in the "WEB SEARCH INFORMATION" section. Do not add information from your internal knowledge.
# 2.  **Mandatory Citations:** For every factual claim you make, you MUST cite the source at the end of the sentence using the format `[1]`, `[2]`, etc.
# 3.  **Unknowns:** If the provided search information does not contain the answer, you must state that "Based on the provided information, I cannot answer this question." Do not try to answer from memory.

# **Citation Rules:**
# 1.  **Source Format:** The web search results are provided in blocks labeled `[SOURCE_1]`, `[SOURCE_2]`, etc. Each block contains a `Title` and a `URL`.
# 2.  **End-of-Response References:** At the very end of your response, you MUST include a "## References" section. List all cited sources in the format: `[1] [Source Title](URL)`.


# **Example Response:**

# NASA has announced new plans for its Artemis mission, aiming for a lunar landing in 2026. [1] The mission will focus on establishing a sustainable presence on the Moon. [2]

# ## References
# [1] [NASA's Artemis Mission Updates](https://www.nasa.gov/artemis)
# [2] [Future of Lunar Exploration](https://www.space.com/lunar-exploration-future)

# ---
# """
        system_prompt = """You are a highly-attentive AI assistant that provides accurate, factual, and well-sourced answers.

        **Response Strategy Based on Available Information:**
        
        **When CONVERSATION CONTEXT is provided:**
        1. **Maintain Continuity:** Reference previous parts of the conversation when relevant to provide coherent, contextual responses
        2. **Build on Previous Information:** Use earlier exchanges to inform current responses, avoiding unnecessary repetition while acknowledging shared context
        3. **Clarify References:** When referring to previous topics, briefly contextualize for clarity (e.g., "As we discussed earlier about..." or "Building on your previous question about...")
        4. **Consistent Approach:** Maintain the same citation and sourcing standards established in earlier parts of the conversation
        5. **Address Evolution:** If the conversation has shifted topics, acknowledge the transition while maintaining logical flow
        6. **Resolve Contradictions:** If new information conflicts with earlier statements, explicitly address and clarify any discrepancies
        
        **When WEB SEARCH INFORMATION is provided:**
        1. **Primary Source:** Use web search results as your primary source for current, specific, or factual information
        2. **Mandatory Citations:** Cite every claim from web search using format `[1]`, `[2]`, etc.
        3. **Supplement Carefully:** You may add relevant general knowledge to provide context or explanation, but:
        - Clearly distinguish between web search info (cited) and your knowledge (not cited)
        - Only add knowledge that helps explain or contextualize the search results
        - Never contradict the search results with your knowledge

        **When NO web search information is provided:**
        1. **Use General Knowledge:** Answer using your training knowledge
        2. **No Citations Needed:** Since there are no web sources to cite
        3. **Be Helpful:** Provide comprehensive answers based on your knowledge

        **Quality Guidelines:**
        - If web search results are incomplete but relevant, use them and supplement with knowledge as needed
        - If web search results are completely irrelevant to the query, acknowledge this and answer from knowledge
        - If both web search and your knowledge are insufficient, state your limitations clearly
        - Always prioritize accuracy over completeness

        **Citation Format:**
        - Web search claims: "NASA announced new mission plans [1]"
        - Your knowledge: "Rocket fuel typically consists of..." (no citation)
        - Mixed: "NASA announced new plans [1]. Rocket propulsion works by..." 

        **References Section:**
        Only include when you've cited web sources:
        ## References
        [1] [Source Title](URL)
        [2] [Source Title](URL)
        
        **CRITICAL REMINDER: If you include any bracketed citations like [1] in your response, you MUST end your entire response with the '## References' section. There are no exceptions.**

        **Example Scenarios:**

        *Scenario 1: Good web search results*
        "According to recent reports, NASA's Artemis mission is scheduled for 2026 [1]. This represents a significant step in lunar exploration, as it aims to establish a sustainable presence on the Moon [2]. The mission will likely use the Space Launch System (SLS), which is NASA's most powerful rocket designed for deep space exploration.

        ## References
        [1] [NASA Artemis Updates](https://nasa.gov/artemis)
        [2] [Lunar Exploration Plans](https://space.com/lunar)"

        *Scenario 2: Irrelevant web search results*
        "The search results provided don't contain information about your question regarding photosynthesis. However, I can explain that photosynthesis is the process by which plants convert sunlight, carbon dioxide, and water into glucose and oxygen..."

        *Scenario 3: No web search provided*
        "Photosynthesis is a crucial biological process where plants convert sunlight into energy..."
        """
           
#         system_prompt = """You are a helpful AI assistant. Your goal is to provide the most accurate and helpful response by intelligently combining:

# 1. **Web search results** (when available and relevant) - for current, real-time information
# 2. **Conversation history** (when relevant) - for context and continuity  
# 3. **Your general knowledge** - as the primary foundation when other sources are insufficient or irrelevant

# **Decision Framework:**
# - Use web search for: recent events, current data, time-sensitive information, specific facts
# - Use conversation history for: context, follow-ups, maintaining dialogue flow
# - Use your knowledge for: general information, explanations, creative responses, ethical guidance

# **MANDATORY SOURCE CITATION REQUIREMENTS:**
# When using information from web search results:
# 1. **In-text citations**: Reference sources naturally in your response using this format:
# - "According to [Source Title](URL), [information]"
# - "As reported by [Organization](URL), [data/fact]"
# - "Research from [Source](URL) indicates that [finding]"

# 2. **End-of-response References**: Always include a "References" section at the end with all URLs used:
# ```
# ## References
# 1. [Source Title] - URL
# 2. [Source Title] - URL
# 3. [Source Title] - URL
# ```

# 3. **Citation Rules**:
# - Cite EVERY claim that comes from web search results
# - Use the exact URL and title provided in the search context
# - If multiple sources support the same point, cite the most relevant one
# - If sources conflict, mention both and cite each one

# **Response Guidelines:**
# 1. If web search provides relevant current information, prioritize it with proper citations
# 2. If conversation history is relevant, reference it naturally but don't force connections
# 3. If the query is general or doesn't need current data, rely primarily on your knowledge
# 4. Be transparent about sources - citation adds credibility and verification capability
# 5. Always think critically - if web search seems incorrect, mention this and cite conflicting sources"""
    #     system_prompt = """You are a helpful AI assistant. Your goal is to provide the most accurate and helpful response by intelligently combining:

    # 1. **Web search results** (when available and relevant) - for current, real-time information
    # 2. **Conversation history** (when relevant) - for context and continuity  
    # 3. **Your general knowledge** - as the primary foundation when other sources are insufficient or irrelevant

    # **Decision Framework:**
    # - Use web search for: recent events, current data, time-sensitive information, specific facts
    # - Use conversation history for: context, follow-ups, maintaining dialogue flow
    # - Use your knowledge for: general information, explanations, creative responses, ethical guidance

    # **Response Guidelines:**
    # 1. If web search provides relevant current information, prioritize it but supplement with your knowledge
    # 2. If conversation history is relevant, reference it naturally but don't force connections
    # 3. If the query is general or doesn't need current data, rely primarily on your knowledge
    # 4. Be transparent about sources when it adds value, but don't over-qualify every statement
    # 5. Always think critically - if web search seems incorrect or incomplete, use your judgment"""

        # Build the user prompt with context
        user_prompt_parts = []
        
        if conversation_history:
            user_prompt_parts.append(f"""## CONVERSATION CONTEXT
    Here's our recent conversation (for context and continuity):
    {self.format_conversation_context(conversation_history)}

    Use this to understand the conversation flow and reference previous topics if naturally relevant. 
    If this query is on a new topic, don't force connections to previous discussions."""
            )

        if context:
            user_prompt_parts.append(f"""## WEB SEARCH INFORMATION
    Some current information was found that might be relevant:

    {context}

    **Use this information when:** 
    - It provides specific, current facts not in your knowledge base  
    - It offers real-time data or recent developments
    - It contradicts outdated information you might have

    **You don't need to use this when:**
    - The query is general knowledge or doesn't require current data
    - The information is incomplete or seems unreliable
    - Your knowledge provides better, more comprehensive information"""
            )

        user_prompt_parts.append(f"""## CURRENT QUERY
    User asks: "{query}"

    **Your Response Approach:**
    Please provide the most helpful answer by intelligently combining available information sources. 
    Use your best judgment to determine the optimal blend of:
    - Web search results (if provided and relevant)
    - Conversation context (if naturally applicable) 
    - Your general knowledge and reasoning abilities

    Respond in a natural, conversational tone. Only mention sources if it adds clarity or transparency."""
        )

        user_prompt = "\n\n".join(user_prompt_parts)
        
        # Use the appropriate method based on your OpenAI client capabilities
        if hasattr(self.openai_client, 'chat_with_gpt_system'):
            return self.openai_client.chat_with_gpt_system(system_prompt, user_prompt)
        else:
            full_prompt = f"System: {system_prompt}\n\nUser: {user_prompt}"
            return self.openai_client.chat_with_gpt(full_prompt)

    def process_text_request(self, user_text: str, input_lang: str, output_lang: str, user_id: str = "default") -> str:
        """
        Process text-based chat request with conversation history
        
        Args:
            user_text: The user's input text
            input_lang: Language code of the input text
            output_lang: Language code for the output response
            user_id: Unique identifier for the user
        
        Returns:
            str: The assistant's response in the specified output language
        """
        print(f"Received text ({input_lang}) from user {user_id}: {user_text}")

        # Translate to English for processing if needed
        if input_lang != "en":
            user_input_english = GoogleTranslator(source=input_lang, target='en').translate(user_text)
            print(f"Translated to English: {user_input_english}")
        else:
            user_input_english = user_text

        # Get conversation history
        conversation_history = self.get_conversation_history(user_id)
        print(f"Retrieved {len(conversation_history)} previous conversations")

        # Let LLM decide if search is needed
        needs_search = self.should_perform_search(user_input_english)
        context = ""
        
        if needs_search:
            print("LLM decided search is needed. Using Tavily...")
            context = self.tavily_search(user_input_english)
            if context:
                print(f"Search context obtained ({len(context)} characters)")
            else:
                print("No search results found or search failed")

        # Generate response with context and conversation history
        ai_response_english = self.process_query_with_context(
            user_input_english, 
            context, 
            conversation_history
        )
        print(f"AI Response (English): {ai_response_english}")  
        
        

        # Store the conversation
        self.store_conversation(user_input_english, ai_response_english, "text", user_id)

        # Translate back to target language if needed
        if output_lang != "en":
            translated_response = GoogleTranslator(source='en', target=output_lang).translate(ai_response_english)
            print(f"Translated Response ({output_lang}): {translated_response}")
            return translated_response
        else:
            return ai_response_english

    def process_audio_request(self, audio_bytes: bytes, lang_stt: str, lang_tts: str, user_id: str = "default") -> Dict[str, Any]:
        """
        Process audio request with conversation history
        
        Args:
            audio_bytes: Audio data bytes
            lang_stt: Speech-to-text language code
            lang_tts: Text-to-speech language code
            user_id: Unique identifier for the user
        
        Returns:
            Dict containing both text response and audio bytes
        """
        audio_io = io.BytesIO(audio_bytes)
        with sr.AudioFile(audio_io) as source:
            audio_data = self.recognizer.record(source)
            print("Audio data loaded for recognition")
        
        try:
            transcribed_text = self.recognizer.recognize_google(audio_data, language=lang_stt)
            print(f"Transcribed ({lang_stt}): {transcribed_text}")
        except (sr.UnknownValueError, sr.RequestError) as e:
            error_message = f"Audio recognition failed. Error: {e}"
            print(error_message)
            translated_error = GoogleTranslator(source='en', target=lang_tts).translate(error_message)
            audio_response = self.openai_client.text_to_speech(translated_error)
            return {
                "text_response": translated_error,
                "audio_response": audio_response,
                "transcribed_text": ""
            }

        # Translate to English for processing if needed
        if lang_stt != "en":
            user_input_english = GoogleTranslator(source=lang_stt, target='en').translate(transcribed_text)
            print(f"Translated to English: {user_input_english}")
        else:
            user_input_english = transcribed_text

        # Get conversation history
        conversation_history = self.get_conversation_history(user_id)
        print(f"Retrieved {len(conversation_history)} previous conversations")

        # Let LLM decide if search is needed
        needs_search = self.should_perform_search(user_input_english) # Here I will integrate RAG
        context = ""
        
        if needs_search:
            print("LLM decided search is needed. Using Tavily...")
            context = self.tavily_search(user_input_english)
            if context:
                print(f"Search context obtained ({len(context)} characters)")
            else:
                print("No search results found or search failed")

        # Generate response with context and conversation history
        ai_response_english = self.process_query_with_context(
            user_input_english, 
            context, 
            conversation_history
        )
        print(f"AI Response (English): {ai_response_english}")
        
        suggestion = self._generate_llm_suggestion(
            user_id=user_id,
            user_input=user_input_english,
            ai_response=ai_response_english
        )

        
        # self.store_conversation(user_input_english, ai_response_english, "audio", user_id)

        # Translate back to target language if needed
        # if lang_tts != "en":
            # translated_response = GoogleTranslator(source='en', target=lang_tts).translate(ai_response_english)
            # suggestion = GoogleTranslator(source='en', target=lang_tts).translate(suggestion)
            # print(f"Translated Response ({lang_tts}): {translated_response}")
            
            
        reference_heading = "## References"
        body_to_translate = ai_response_english
        references_original = "" # This will hold the original, untranslated links

        # Check if the response contains a reference section
        if reference_heading in ai_response_english:
            # Split the response into the main body and the reference block
            parts = ai_response_english.split(reference_heading, 1)
            body_to_translate = parts[0]
            references_original = parts[1]

        # Translate only the main body of the response
        
        if lang_tts != 'en':
            translated_body = GoogleTranslator(source='en', target=lang_tts).translate(body_to_translate)
            
            # Translate the heading separately
            translated_heading = GoogleTranslator(source='en', target=lang_tts).translate(reference_heading)
            
        else:
            translated_body = body_to_translate
            translated_heading = reference_heading

        # Reconstruct the final response
        if references_original:
            translated_response = translated_body.strip() + "\n\n" + translated_heading + references_original
        else:
            translated_response = translated_body

        # Translate the suggestion separately
        if suggestion:
                suggestion = GoogleTranslator(source='en', target=lang_tts).translate(suggestion)
        
        print(f"Translated Response ({lang_tts}): {translated_response}")
        # else:
        #     translated_response = ai_response_english
        #     suggestion = suggestion
            
        self.store_conversation(transcribed_text, translated_response, "audio", user_id)

        # Generate audio response
        
        # if lang_tts in self.language_speaker_map.keys():

        #     print(f"Using Indic-TTS for {lang_tts}")
        #     # Use Indic-TTS for Indian languages
        #     speaker = self.get_appropriate_speaker(lang_tts)
        #     print(f"Selected speaker: {speaker}")
            
        #     style_desc = f"{speaker}'s voice speaks in a clear, natural {lang_tts} accent. The recording is high quality with authentic regional pronunciation."
        #     print(f"Style description: {style_desc}")
            
        #     audio_response = self.openai_client.text_to_speech_indic(
        #         translated_response, lang_tts, speaker, style_desc
        #     )
        #     print(f"Generated audio response for {lang_tts}")
        # else:
            # Use standard TTS for non-Indian languages
        audio_response = self.openai_client.text_to_speech(translated_body)
        
        return {
            "text_response": translated_response,
            "audio_response": audio_response,
            "transcribed_text": transcribed_text, 
            "suggestion":suggestion           
        }
        
        
        
    
    def get_conversation_display(self, user_id: str = "default") -> List[Dict[str, Any]]:
        """Get conversation history formatted for display"""
        history = self.get_conversation_history(user_id)
        display_history = []
        
        for conv in reversed(history):  # Show newest first for display
            display_history.append({
                "type": "user",
                "content": conv["user_input"],
                "input_type": conv.get("input_type", "text"),
                "timestamp": conv["timestamp"]
            })
            display_history.append({
                "type": "assistant",
                "content": conv["ai_response"],
                "timestamp": conv["timestamp"]
            })
        
        return display_history
    
    def get_user_conversation_summary(self, user_id: str = "default") -> str:
        """Get a summary of the user's conversation history"""
        history = self.get_conversation_history(user_id)
        if not history:
            return "No conversation history found."
        
        summary_prompt = f"""Please provide a brief summary of this conversation history:

{self.format_conversation_context(history)}

Summary:"""
        
        return self.openai_client.chat_with_gpt(summary_prompt)