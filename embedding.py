from typing import List
import lancedb
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from dotenv import load_dotenv
from lancedb.embeddings import get_registry
from lancedb.pydantic import LanceModel, Vector
from openai import OpenAI
from utils.tokenizer import OpenAITokenizerWrapper
import warnings
import logging
from logging.handlers import RotatingFileHandler
import time
import os
from pathlib import Path

# Suppress PyTorch warnings for Docling
warnings.filterwarnings("ignore", message=".*pin_memory.*")

load_dotenv()

# Initialize OpenAI client
client = OpenAI()

tokenizer = OpenAITokenizerWrapper()  # Load custom tokenizer for OpenAI
MAX_TOKENS = 8191  # text-embedding-3-large's maximum context length

# Configure logging
def setup_logging(log_file="pdf_processing.log", max_size_bytes=5*1024*1024, backup_count=3):
    """Set up logging with file and console output, including log rotation."""
    logger = logging.getLogger('PDFProcessing')
    logger.setLevel(logging.DEBUG)

    if not logger.handlers:
        # Console handler for real-time output
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_format = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_format)

        # File handler with rotation
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=max_size_bytes,
            backupCount=backup_count
        )
        file_handler.setLevel(logging.DEBUG)
        file_format = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(file_format)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger

# Initialize logger
logger = setup_logging()

def main():
    file_path = "input/Prabhavathi Gnanasundar_CV.pdf"
    output_dir = Path("data/lancedb")
    logger.debug(f"Starting processing for {file_path}")

    # Create output directory for LanceDB
    os.makedirs(output_dir, exist_ok=True)
    logger.debug(f"Created output directory: {output_dir}")

    try:
        # Extract the data
        logger.info(f"Converting document: {file_path}")
        start_time = time.time()
        converter = DocumentConverter()
        result = converter.convert(file_path)
        end_time = time.time()
        logger.info(f"Document conversion completed in {end_time - start_time:.2f} seconds")

        # Apply hybrid chunking
        logger.info("Applying hybrid chunking")
        start_time = time.time()
        chunker = HybridChunker(
            tokenizer=tokenizer,
            max_tokens=MAX_TOKENS,
            merge_peers=True,
        )
        chunk_iter = chunker.chunk(dl_doc=result.document)
        chunks = list(chunk_iter)
        end_time = time.time()
        logger.info(f"Chunking completed in {end_time - start_time:.2f} seconds")
        logger.info(f"Number of chunks generated: {len(chunks)}")

        # Create LanceDB database and table
        logger.info("Connecting to LanceDB and creating table")
        start_time = time.time()
        db = lancedb.connect("data/lancedb")
        func = get_registry().get("openai").create(name="text-embedding-3-large")

        # Define metadata schema
        class ChunkMetadata(LanceModel):
            filename: str | None
            page_numbers: List[int] | None
            title: str | None

        # Define main schema
        class Chunks(LanceModel):
            text: str = func.SourceField()
            vector: Vector(func.ndims()) = func.VectorField()
            metadata: ChunkMetadata

        table = db.create_table("docling", schema=Chunks, mode="overwrite")
        logger.info("LanceDB table created successfully")

        # Prepare chunks for the table
        logger.debug("Preparing chunks for LanceDB insertion")
        processed_chunks = [
            {
                "text": chunk.text,
                "metadata": {
                    "filename": chunk.meta.origin.filename,
                    "page_numbers": [
                        page_no
                        for page_no in sorted(
                            set(
                                prov.page_no
                                for item in chunk.meta.doc_items
                                for prov in item.prov
                            )
                        )
                    ]
                    or None,
                    "title": chunk.meta.headings[0] if chunk.meta.headings else None,
                },
            }
            for chunk in chunks
        ]
        logger.debug(f"Prepared {len(processed_chunks)} chunks for insertion")

        # Add chunks to the table (automatically embeds)
        logger.info("Adding chunks to LanceDB table")
        start_time_embedding = time.time()
        table.add(processed_chunks)
        end_time_embedding = time.time()
        logger.info(f"Embedding and insertion completed in {end_time_embedding - start_time_embedding:.2f} seconds")

        # Load and verify the table
        logger.info("Loading table for verification")
        row_count = table.count_rows()
        logger.info(f"Table contains {row_count} rows")
        logger.debug("Sample table data:\n" + str(table.to_pandas().head()))

        logger.info("Processing complete")

    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise
    except Exception as e:
        logger.critical(f"Error during processing: {e}")
        raise

if __name__ == "__main__":
    main()