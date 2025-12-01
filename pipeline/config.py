"""
Configuration management for the pharma pipeline.

Loads environment variables and provides configuration objects.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import Field, AliasChoices, field_validator
from pydantic_settings import BaseSettings


# Load environment variables from .env file
# Find .env in project root
project_root = Path(__file__).parent.parent
env_file = project_root / ".env"
load_dotenv(env_file, override=True)


class Neo4jConfig:
    """Neo4j database configuration.
    
    Reads from environment (accepts multiple naming conventions):
    - NEO4J_URI: Database URI
    - NEO4J_USER or NEO4J_USERNAME: Database username  
    - NEO4J_PASSWORD: Database password
    """
    
    def __init__(self):
        self.uri = os.getenv('NEO4J_URI')
        if not self.uri:
            raise ValueError("NEO4J_URI not found in environment")
        
        # Try multiple variations for username
        self.user = os.getenv('NEO4J_USER') or os.getenv('NEO4J_USERNAME') or os.getenv('neo4j_username')
        if not self.user:
            raise ValueError("NEO4J_USER or NEO4J_USERNAME not found in environment")
        
        self.password = os.getenv('NEO4J_PASSWORD') or os.getenv('neo4j_password')
        if not self.password:
            raise ValueError("NEO4J_PASSWORD not found in environment")
        
        # Database name (defaults to 'neo4j')
        self.database = os.getenv('NEO4J_DATABASE') or 'neo4j'


class OpenAIConfig:
    """OpenAI API configuration.
    
    Reads directly from environment:
    - OPENAI_API_KEY: Your OpenAI API key
    - EXTRACT_MODEL: Model name (e.g., gpt-5-nano, gpt-4o, gpt-4o-mini)
    - EMBEDDING_MODEL: Embedding model (e.g., text-embedding-3-small)
    """
    
    def __init__(self):
        self.openai_api_key = os.getenv('OPENAI_API_KEY')
        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY not found in environment")
        
        self.extract_model = os.getenv('EXTRACT_MODEL')
        if not self.extract_model:
            raise ValueError("EXTRACT_MODEL not found in environment")
        
        # Embedding model (defaults to text-embedding-3-small)
        self.embedding_model = os.getenv('EMBEDDING_MODEL', 'text-embedding-3-small')
    
    @property
    def api_key(self) -> str:
        """Alias for backward compatibility."""
        return self.openai_api_key


class PipelineConfig(BaseSettings):
    """Pipeline execution configuration.
    
    Configurable parameters for pipeline behavior.
    """
    
    # Parallelization
    max_concurrent_requests: int = Field(
        default=20,
        description="Maximum number of concurrent OpenAI API requests"
    )
    
    # Retry logic
    max_retries: int = Field(
        default=3,
        description="Maximum number of retry attempts for failed extractions"
    )
    
    retry_wait_seconds: int = Field(
        default=2,
        description="Initial wait time between retries (exponential backoff)"
    )
    
    # Paths
    data_dir: Path = Field(
        default=Path("data"),
        description="Directory containing PDF documents"
    )
    
    metadata_csv: Path = Field(
        default=Path("documents_metadata.csv"),
        description="CSV file with document metadata"
    )
    
    logs_dir: Path = Field(
        default=Path("logs"),
        description="Directory for log files"
    )
    
    failed_extractions_dir: Path = Field(
        default=Path("failed_extractions"),
        description="Directory for failed extraction records"
    )
    
    # Temperature for LLM extraction
    extraction_temperature: float = Field(
        default=0.0,
        description="Temperature for extraction (0 = deterministic)"
    )
    
    model_config = {
        "env_file": ".env",
        "case_sensitive": False,
        "extra": "ignore"  # Ignore extra fields in .env
    }


class Config:
    """Main configuration container."""
    
    def __init__(self):
        self.neo4j = Neo4jConfig()
        self.openai = OpenAIConfig()
        self.pipeline = PipelineConfig()
        
        # Ensure directories exist
        self.pipeline.logs_dir.mkdir(exist_ok=True)
        self.pipeline.failed_extractions_dir.mkdir(exist_ok=True)


# Global configuration instance
config = Config()

