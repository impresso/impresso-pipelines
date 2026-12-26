"""
Language identification pipeline using the floret model.

This module provides a pipeline for detecting the language of text using
pre-trained floret models from the Hugging Face Hub.

"""

import logging
import re
from typing import Any, Dict, List, Optional

import floret
from huggingface_hub import hf_hub_download, list_repo_files, scan_cache_dir

logger = logging.getLogger(__name__)

DEFAULT_REPO_ID = "impresso-project/impresso-floret-langident"
# Used when neither a model nor a revision is requested, so that a newly published
# model does not change results without a new release of this package.
DEFAULT_MODEL_ID = "langident-v1.0.0.bin"
# Commit of the tag v1.0.0. The commit hash cannot be moved, and it is also found
# offline in caches that were filled from this commit under the name "main".
DEFAULT_REVISION = "48df7e6221b225a5e1bafbfc0a555119c9cce866"


class LangIdentPipeline:
    """
    Pipeline for language identification using a pre-trained floret model

    The pipeline automatically downloads and caches models from Hugging Face Hub.
    By default, it uses the model pinned in ``DEFAULT_MODEL_ID`` and
    ``DEFAULT_REVISION``. To use the newest published model, pass ``revision="main"``.

    Example:
        >>> pipeline = LangIdentPipeline()
        >>> result = pipeline("Ceci est un texte en français")
        >>> print(result['language'])
        'fr'
    """

    def __init__(
        self,
        model_id: Optional[str] = None,
        repo_id: str = DEFAULT_REPO_ID,
        revision: Optional[str] = None,
        local_files_only: bool = False,
    ) -> None:
        """
        Initialize the language identification pipeline.

        Args:
            model_id: Specific model file to use (e.g., "langident-v1.2.3.bin").
                If None and a revision or another repository is given, the newest
                model there is selected. Otherwise DEFAULT_MODEL_ID is used.
            repo_id: Hugging Face repository ID containing the models.
            revision: Git revision of the repository (branch, tag, or commit).
                If None, DEFAULT_REVISION is used for the default model and
                "main" for any other model or repository.
            local_files_only: If True, only use cached files without network
                access (default: False).

        Raises:
            ValueError: If no model files are found in the repository.
        """
        if model_id is None and revision is None and repo_id == DEFAULT_REPO_ID:
            model_id = DEFAULT_MODEL_ID
            revision = DEFAULT_REVISION
        if revision is None:
            revision = "main"

        if model_id is None:
            logger.info(f"No model specified, fetching latest from {repo_id}")

            # Get model files either from Hub or local cache
            if local_files_only:
                repo_files = self._scan_local_cache(repo_id, revision)
                logger.info(f"Offline mode: discovered {len(repo_files)} cached files")
            else:
                repo_files = list_repo_files(repo_id, revision=revision)

            model_files = [
                file
                for file in repo_files
                if re.match(r"langident-v\d+\.\d+\.\d+\.bin", file)
            ]

            if not model_files:
                raise ValueError(f"No model files found in repository {repo_id}")

            # Sort model files by semantic version and select the newest
            model_files.sort(
                key=lambda x: list(
                    map(int, re.search(r"v(\d+\.\d+\.\d+)", x).group(1).split("."))
                ),
                reverse=True,
            )
            model_id = model_files[0]
            logger.info(f"Selected latest model: {model_id}")
        else:
            logger.info(f"Using specified model: {model_id}")

        logger.debug(f"Downloading model from {repo_id}/{model_id}")
        model_path = hf_hub_download(
            repo_id=repo_id,
            filename=model_id,
            revision=revision,
            local_files_only=local_files_only,
        )
        logger.debug(f"Model downloaded to: {model_path}")

        self.model = floret.load_model(model_path)
        self.model_name = model_id
        logger.info(f"Language identification model loaded: {self.model_name}")

    def _scan_local_cache(self, repo_id: str, revision: str) -> List[str]:
        """
        Scan the local Hugging Face cache for available model files.

        Discovers cached files for the configured repository and revision,
        enabling offline operation when the cache is already populated.

        Args:
            repo_id: Hugging Face repository ID
            revision: Repository revision to scan for

        Returns:
            List of filenames available in the local cache

        Note:
            Returns an empty list if the repository/revision is not found in cache.
        """
        try:
            cache_info = scan_cache_dir()
            for repo in cache_info.repos:
                if repo.repo_id == repo_id:
                    # Find matching revision
                    for rev_info in repo.revisions:
                        # Match by commit hash or by refs (branches/tags)
                        if rev_info.commit_hash == revision or revision in getattr(
                            rev_info, "refs", []
                        ):
                            # Extract filenames from cached files
                            files = [f.file_name for f in rev_info.files]
                            logger.debug(
                                f"Found {len(files)} files in cache for"
                                f" {repo_id}@{revision}"
                            )
                            return files
            logger.warning(
                f"No cached files found for {repo_id}@{revision}. "
                "Initialization may fail in offline mode."
            )
            return []
        except Exception as e:
            logger.warning(
                f"Failed to scan cache: {e}. Initialization may fail in offline mode."
            )
            return []

    def __call__(
        self, text: str, diagnostics: bool = False, model_id: bool = False
    ) -> Dict[str, Any]:
        """
        Identify the language of the given text.

        Args:
            text: Input text to identify the language for.
            diagnostics: If True, includes top 300 language predictions with scores.
            model_id: If True, includes the model filename in the output.

        Returns:
            Dictionary containing:
                - language (str): Detected language code (e.g., 'en', 'fr', 'de')
                - score (float): Confidence score between 0 and 1
                - diagnostics (dict, optional): Top language predictions if requested
                - model_id (str, optional): Model filename if requested

        Example:
            >>> pipeline = LangIdentPipeline()
            >>> result = pipeline("Hello world", diagnostics=True)
            >>> result['language']
            'en'
            >>> result['score']
            0.98
        """
        # Normalize text: replace newlines with spaces
        normalized_text = text.replace("\n", " ")

        logger.debug(f"Identifying language for text of length {len(text)}")

        # Get predictions (k=300 for diagnostics, k=1 for standard)
        k = 300 if diagnostics else 1
        # Floret's scalar path uses np.array(copy=False), incompatible with
        # NumPy 2. Its batch API avoids that conversion for the same prediction.
        batch_languages, batch_scores = self.model.predict([normalized_text], k=k)
        languages, scores = batch_languages[0], batch_scores[0]

        # Round scores to 2 decimal places
        scores = [round(float(score), 2) for score in scores]

        top_language = languages[0].replace("__label__", "")
        top_score = scores[0]

        logger.debug(f"Detected language: {top_language} (score: {top_score})")

        result: Dict[str, Any] = {"language": top_language, "score": top_score}

        if diagnostics:
            language_predictions: List[Dict[str, Any]] = [
                {"language": lang.replace("__label__", ""), "score": score}
                for lang, score in zip(languages, scores)
            ]
            result["diagnostics"] = {"languages": language_predictions}
            logger.debug(f"Returning {len(language_predictions)} language predictions")

        if model_id:
            result["model_id"] = self.model_name

        return result
