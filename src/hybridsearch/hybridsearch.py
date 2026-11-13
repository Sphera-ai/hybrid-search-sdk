from __future__ import annotations

import logging

import requests as req  # type: ignore

from .exceptions import (
    CollectionAlreadyExists,
    CollectionNotFound,
    InvalidApiKey,
    InvalidRequest,
    ServerError,
)
from .models import Document, EmbeddingModel, Entry, Filter, ReRankModel

logger = logging.getLogger(__name__)

# Shared session with connection pooling and a default timeout: requests has
# NO default timeout, so a hung server would block the client forever. The
# default is generous because create-document can legitimately take minutes
# (chunking + embedding + indexing of large files).
DEFAULT_TIMEOUT_SECONDS = 500.0


class _TimeoutSession(req.Session):
    def request(self, method, url, **kwargs):  # type: ignore[override]
        kwargs.setdefault("timeout", DEFAULT_TIMEOUT_SECONDS)
        return super().request(method, url, **kwargs)


session: req.Session = _TimeoutSession()

# Error bodies are embedded in exceptions surfaced to callers, so keep them
# short: a proxy or gateway can answer with a whole HTML page.
MAX_ERROR_BODY_CHARS = 512


def _body_snippet(response: req.Response) -> str:
    """Return a short, single-line excerpt of a response body."""
    try:
        text = response.text
    except Exception:  # pragma: no cover - defensive, requests never raises here
        return ""

    text = " ".join(text.split())
    if len(text) > MAX_ERROR_BODY_CHARS:
        text = f"{text[:MAX_ERROR_BODY_CHARS]}..."
    return text


def _server_error_from_response(response: req.Response) -> ServerError:
    """Build a ServerError out of a failed HTTP response.

    The service normally answers with
    ``{"detail": {"error_type": ..., "strerror": ...}}``, but gateways,
    proxies and crashes can return an empty or non-JSON body. Parsing must
    never raise a JSONDecodeError that hides the real HTTP failure.
    """
    try:
        payload = response.json()
    except ValueError:
        payload = None

    detail = payload.get("detail") if isinstance(payload, dict) else None

    if isinstance(detail, dict):
        err_type = str(detail.get("error_type") or "unknown")
        message = str(detail.get("strerror") or detail)
    elif isinstance(detail, str) and detail.strip():
        err_type = "unknown"
        message = detail
    else:
        err_type = "http"
        message = _body_snippet(response) or (
            f"HTTP {response.status_code} {response.reason}".strip()
        )

    return ServerError(err_type, message, status_code=response.status_code)


def _parse_json_response(response: req.Response):
    """Decode a success response, reporting non-JSON bodies as ServerError."""
    try:
        return response.json()
    except ValueError as exc:
        raise ServerError(
            "invalid_response",
            f"Could not decode response body: {exc}",
            status_code=response.status_code,
        ) from exc


class HybridSearch:
    def __init__(self, api_key: str, url: str = "http://localhost", port: int = 8002):
        """This class is used to interact with the microservice typesense+fastapi

        Args:
            api_key (str): API key to access the database
            url (str, optional): URL of the microservice. Defaults to "localhost".
            port (int, optional): Port of the microservice. Defaults to 8002.
        """

        self.api_key = api_key
        self.port = port
        self.url = url

    def check_api_key(self):
        """
        This function checks if the API key is valid.
        Returns true if the API key is valid.
        """
        status_code = session.get(
            f"{self.url}:{self.port}/api-key",
            headers={"x-typesense-api-key": self.api_key},
        ).status_code

        if status_code == 500:
            logger.error("Internal server error")
            return False
        if status_code != 200:
            logger.error("Invalid API key")
            return False

        logger.info("API key is valid")
        return True

    def create_custom_collection(self, collection_name: str, schema: dict):
        """This function creates a collection in the database with the provided schema.

        Example schema:
        ```json
        {
            "fields": [
                {"name": ".*", "type": "auto"},
                {"name": "text", "type": "string"},
                {
                    "name": "embedding",
                    "type": "float[]",
                    "embed": {
                        "from": ["text"],
                        "model_config": {"model_name": "ts/multilingual-e5-small"},
                    },
                },
                {"name": "page", "type": "int32"},
                {"name": "start_sentence", "type": "int32"},
                {"name": "end_sentence", "type": "int32"},
                {"name": "entry_id", "type": "string"}
            ]
        }
        ```

        Args:
            collection_name (str, required): Name of the collection
            schema (dict, required): schema of the fields

        Returns:
            json: response of the created collection
        """

        response = session.post(
            f"{self.url}:{self.port}/create-collection-custom",
            headers={"x-typesense-api-key": self.api_key},
            params={
                "collection_name": collection_name,
            },
            json=schema,
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code == 409:
            logger.error("Collection already exists")
            raise CollectionAlreadyExists(collection_name=collection_name)

        if response.status_code == 500:
            logger.error("Internal server error")
            raise _server_error_from_response(response)

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def create_collection(
        self,
        collection_name: str,
        model_name: EmbeddingModel = EmbeddingModel.MULTILINGUAL_E5_SMALL,
        prev_next_chunks: bool = False,
    ):
        """This function creates a document collection in the database,
        with a text field which is embedded with the model specified or the default ts/multilingual-e5-small.

        The default collections is created with the following schema:

        {
            id: string
            embedding: float,
            text: string,
            start_sentence: int,
            end_sentence: int,
            page: int,
            file_id: string
        }

        If prev_next_chunks is True, the schema will be:
        {
            id: string
            embedding: float,
            text: string,
            start_sentence: int,
            end_sentence: int,
            page: int,
            file_id: string
            prev_chunk: string not indexed
            next_chunk: string not indexed
        }

        Args:
            collection_name (str, required): Name of the collection
            model_name (EmbeddingModel): The model to use for embeddings. Defaults to EmbeddingModel.MULTILINGUAL_E5_SMALL.
            prev_next_chunks (bool): Whether to include previous and next chunks texts in the schema. Defaults to False.

        Returns:
            response: dict

        Raises:

        """
        response = session.post(
            f"{self.url}:{self.port}/create-collection",
            headers={"x-typesense-api-key": self.api_key},
            params={
                "collection_name": collection_name,
                "model_name": model_name.value,
                "prev_next_chunks": prev_next_chunks,
            },
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code == 409:
            logger.error("Collection already exists")
            raise CollectionAlreadyExists(collection_name=collection_name)

        if response.status_code == 500:
            logger.error("Internal server error")
            raise _server_error_from_response(response)

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def get_collection(self, collection_name: str):
        """This function returns the collection with the given name

        Args:
            collection_name (str): Name of the collection

        Returns:
            json: response with the collection information

        Raises:
            CollectionNotFound: If the collection is not founda
            InvalidApiKey: If the API key is invalid
        """
        response = session.get(
            f"{self.url}:{self.port}/collections/{collection_name}",
            headers={"x-typesense-api-key": self.api_key},
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")
        elif response.status_code == 404:
            raise CollectionNotFound("No collection found")
        elif response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def get_all_collections(self):
        """This function returns all the collections in the database

        Returns:
            json: response with a list of json containing information of the collections

        Raises:
            CollectionNotFound: If the collection is not found
            InvalidApiKey: If the API key
        """
        response = session.get(
            f"{self.url}:{self.port}/collections",
            headers={"x-typesense-api-key": self.api_key},
        )
        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")
        elif response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def create_document(
        self,
        collection_name: str,
        document: Document,
    ):
        """This function creates a document in the specified collection.
        The collection must be created before calling this function.
        The collection must be a "document" collection.

        Args:
            collection_name (str): Name of the collection
            schema (dict): schema of the preprocesseing and pdf urls

        Returns:
            json: response
        """

        response = session.post(
            f"{self.url}:{self.port}/create-document",
            headers={"x-typesense-api-key": self.api_key},
            params={"collection_name": collection_name},
            json=document.model_dump(),
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code == 404:
            logger.error("Collection not found")
            raise CollectionNotFound(collection_name)

        if response.status_code in (406, 422):
            logger.error("Invalid request")
            raise InvalidRequest("Invalid request")

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def create_entry(self, collection_name: str, entry: Entry):
        """This function creates an entry in the specified collection.

        Args:
            name (str): The collection name
            entry (Entry): The entry to be created. It contains the field values.

        Returns:
            json: response
        """
        response = session.post(
            f"{self.url}:{self.port}/create-entry",
            headers={"x-typesense-api-key": self.api_key},
            params={"collection_name": collection_name},
            json=entry.model_dump(),
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code == 404:
            logger.error("Collection not found")
            raise CollectionNotFound(collection_name)

        if response.status_code in (406, 422):
            logger.error("Invalid request")
            raise InvalidRequest("Invalid request")

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def delete_collection(self, collection_name: str):
        """This function deletes the collection with the given name.

        Args:
            collection_name (str): Name of the collection

        Returns:
            json: response
        """
        response = session.delete(
            f"{self.url}:{self.port}/collections-delete/{collection_name}",
            headers={"x-typesense-api-key": self.api_key},
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code == 404:
            logger.error("Collection not found")
            raise CollectionNotFound(collection_name)

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return True

    def delete_documents(
        self,
        collection_name: str,
        document_id: str | None = None,
        filter_by: str | None = None,
    ):
        """This function deletes a document in the specified collection.

        Args:
            collection_name (str): Name of the collection.
            document_id (str): Id of the document.
            filter_by (str): Filter that matches the documents to delete.

        Returns:
            json: response
        """
        response = session.delete(
            f"{self.url}:{self.port}/delete-documents",
            headers={"x-typesense-api-key": self.api_key},
            params={
                "collection_name": collection_name,
                "document_id": document_id,
                "filter_by": filter_by,
            },
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code == 404:
            logger.error("Collection not found")
            raise CollectionNotFound(collection_name)

        if response.status_code in (406, 422):
            logger.error("Invalid request")
            raise InvalidRequest("Invalid request")

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return True

    def delete_entries(
        self,
        collection_name: str,
        entry_id: str | None = None,
        filter_by: str | None = None,
    ):
        """This function deletes an entry in the specified collection.

        Args:
            collection_name (str): Name of the collection.
            entry_id (str): Id of the entry.
            filter_by (str): Filter that matches the entries to delete.

        Returns:
            json: response
        """
        response = session.delete(
            f"{self.url}:{self.port}/delete-entries",
            headers={"x-typesense-api-key": self.api_key},
            params={
                "collection_name": collection_name,
                "entry_id": entry_id,
                "filter_by": filter_by,
            },
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code == 404:
            logger.error("Collection not found")
            raise CollectionNotFound(collection_name)

        if response.status_code in (406, 422):
            logger.error("Invalid request")
            raise InvalidRequest("Invalid request")

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return True

    def semantic_search(
        self,
        collection_name: str,
        query: str,
        num_results: int,
        rerank: bool = False,
        rerank_model: ReRankModel = ReRankModel.BGE_RERANKER_LARGE,
        filters: list[Filter] | None = None,
        include_sections: bool = False,
    ):
        """This function performs a semantic search on the specified collection.

        Args:
            collection_name (str): collection name. Can be a comma-separated list of collections
            query (str): Query to search
            num_results (int): Number of results
            rerank (bool, optional): If True, rerank the results. Defaults to False.
            rerank_model (ReRankModel): Model to rerank the results. Defaults to ReRankModel.BGE_RERANKER_LARGE.
            filters (list[Filter], optional): List of filters to apply. Defaults to None.
            include_sections (bool, optional): If True, include the section parents
                (chunk_level=1) of tree-ready collections in the results. Defaults to False.

        Returns:
            json: response
        """
        if filters is None or len(filters) == 0:
            response = session.post(
                f"{self.url}:{self.port}/collections-semanticsearch",
                headers={"x-typesense-api-key": self.api_key},
                params={
                    "collection_name": collection_name,
                    "query": query,
                    "num_results": num_results,
                    "rerank": rerank,
                    "rerank_model": rerank_model.value,
                    "include_sections": include_sections,
                },
            )
        else:
            response = session.post(
                f"{self.url}:{self.port}/collections-semanticsearch",
                headers={"x-typesense-api-key": self.api_key},
                params={
                    "collection_name": collection_name,
                    "query": query,
                    "num_results": num_results,
                    "rerank": rerank,
                    "rerank_model": rerank_model.value,
                    "include_sections": include_sections,
                },
                json=[f.model_dump() for f in filters],
            )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code == 404:
            logger.error("Collection not found")
            raise CollectionNotFound(collection_name)

        if response.status_code in (406, 422):
            logger.error("Invalid request")
            raise InvalidRequest("Invalid request")

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def hybrid_search(
        self,
        collection_name: str,
        query: str,
        num_results: int,
        ft_search_field: str,
        rerank: bool = False,
        rerank_model: ReRankModel = ReRankModel.BGE_RERANKER_LARGE,
        filters: list[Filter] | None = None,
        include_sections: bool = False,
    ):
        """This function performs a hybrid search on the collection, combining semantic search and full text search
        on a field or fields choose by the user

        Args:
            collection_name (str): collection name. Can be a comma-separated list of collections
            query (str): Query to search
            num_results (int): Number of results
            ft_search_field (str): field to execute the full text search
            rerank (bool, optional): If True, rerank the results. Defaults to False.
            rerank_model (ReRankModel): Model to rerank the results. Defaults to ReRankModel.BGE_RERANKER_LARGE.
            filters (list[Filter], optional): List of filters to apply. Defaults to None.
            include_sections (bool, optional): If True, include the section parents
                (chunk_level=1) of tree-ready collections in the results. Defaults to False.

        Returns:
            response: json
        """
        if filters is None or len(filters) == 0:
            response = session.post(
                f"{self.url}:{self.port}/collections-hybridsearch",
                headers={"x-typesense-api-key": self.api_key},
                params={
                    "collection_name": collection_name,
                    "query": query,
                    "num_results": num_results,
                    "search_field": ft_search_field,
                    "rerank": rerank,
                    "rerank_model": rerank_model.value,
                    "include_sections": include_sections,
                },
            )
        else:
            response = session.post(
                f"{self.url}:{self.port}/collections-hybridsearch",
                headers={"x-typesense-api-key": self.api_key},
                params={
                    "collection_name": collection_name,
                    "query": query,
                    "num_results": num_results,
                    "search_field": ft_search_field,
                    "rerank": rerank,
                    "rerank_model": rerank_model.value,
                    "include_sections": include_sections,
                },
                json=[f.model_dump() for f in filters],
            )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code == 404:
            logger.error("Collection not found")
            raise CollectionNotFound(collection_name)

        if response.status_code in (406, 422):
            logger.error("Invalid request")
            raise InvalidRequest("Invalid request")

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def get_model_names(self):
        """This function returns the model names that can be used to embed.

        Returns:
            response: json with a list of the models used for embedding.
        """
        response = session.get(
            f"{self.url}:{self.port}/embedding_models",
            headers={"x-typesense-api-key": self.api_key},
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def get_rerank_model_names(self):
        """This function returns the model names that can be used to rerank.

        Returns:
            response: json with a list of the models used for embedding
        """
        response = session.get(
            f"{self.url}:{self.port}/rerank_models",
            headers={"x-typesense-api-key": self.api_key},
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)

    def get_supported_documents(self):
        """This function returns the supported documents that can be added to a document collection.

        Returns:
            response: json with a list of the supported document formats
        """
        response = session.get(
            f"{self.url}:{self.port}/supported_documents",
            headers={"x-typesense-api-key": self.api_key},
        )

        if response.status_code == 401:
            logger.error("Invalid API key")
            raise InvalidApiKey("Invalid API key")

        if response.status_code != 200:
            logger.error("Error calling the API")
            raise _server_error_from_response(response)

        return _parse_json_response(response)
