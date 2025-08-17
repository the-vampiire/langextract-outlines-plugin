# Copyright 2025 Google LLC.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Outlines provider for LangExtract."""

from __future__ import annotations

import dataclasses
import re
from typing import TYPE_CHECKING, Any

import outlines
from langextract import exceptions, inference, schema
from langextract.providers import registry
from outlines.generator import Generator

from .schema import OutlinesSchema

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from outlines.generator import AsyncBlackBoxGenerator, BlackBoxGenerator, SteerableGenerator
    from outlines.types.dsl import JsonSchema


SUPPORTED_PROVIDERS = ["transformers"]


class OutlinesNotInstalledError(exceptions.InferenceConfigError):
    """Exception raised when Outlines is not available.

    This error is raised when trying to use an Outlines provider but the
    optional Outlines dependencies are not installed.
    """


class OutlinesProviderNotInstalledError(exceptions.InferenceConfigError):
    """Exception raised when an Outlines provider is not available.

    This error is raised when trying to use an Outlines provider but the
    optional Outlines provider dependencies are not installed.
    """


# uses convention "<structured generator>(<provider>):<model>"
# ex: "outlines(transformers):<model>"
@registry.register(
    r"^outlines\(",
    priority=20,
)
@dataclasses.dataclass(init=False)
class OutlinesStructuredGenerationModel(inference.BaseLanguageModel):
    """
    Language model inference using Outlines for structured generation.
    """

    model_id: str = ""

    _output_type: JsonSchema
    _provider: str = ""
    _model_id: str = ""
    _extra_kwargs: dict[str, Any] = dataclasses.field(
        default_factory=dict, repr=False, compare=False
    )
    _generator: SteerableGenerator | BlackBoxGenerator | AsyncBlackBoxGenerator = dataclasses.field(
        init=False, repr=False, compare=False
    )

    def __init__(
        self,
        model_id: str,
        **kwargs,
    ) -> None:
        """Initialize the Outlines structured generation model.

        Args:
          model_id: The Outlines model ID in format "outlines(provider):model".
          _output_type: the default output type derived from examples, provided by the schema to_provider_config()
          **kwargs: Additional parameters passed to Outlines provider.

        Raises:
          InferenceConfigError: If model ID format is invalid.
        """

        # TODO: handle custom output_type (must wrap / check to match the EXTRACTION_KEY format)
        # TODO: handle provider model kwargs
        # TODO: what other kwargs do we need to optimize the model / generator?
        self.model_id = model_id
        self._output_type = kwargs.get("_output_type")
        self._provider, self._model_id = self._parse_model_id(model_id)
        self._extra_kwargs = kwargs or {}
        self._generator = self._create_generator()

        super().__init__(constraint=schema.Constraint(constraint_type=schema.ConstraintType.NONE))

    def apply_schema(self, schema_instance: schema.BaseSchema | None) -> None:
        # ASK: what is this used for if provider kwargs already receives the schema.to_provider_config?
        pass

    def infer(
        self, batch_prompts: Sequence[str], **kwargs
    ) -> Iterator[Sequence[inference.ScoredOutput]]:
        """Runs inference on a list of prompts via Outlines.

        Args:
          batch_prompts: A list of string prompts.
          **kwargs: Additional generation params (temperature, max_tokens, etc.)

        Yields:
          Lists of ScoredOutputs.
        """
        merged_kwargs = self.merge_kwargs(kwargs)

        # ASK: should we be using outlines batch or leave that to LE?

        try:
            # Process each prompt
            for prompt in batch_prompts:
                try:
                    # Generate using the Outlines generator
                    output = self._generator(prompt)

                    # ASK: what is the ScoredOutput for? how should we compute score?
                    # ASK: should outlines perform validation here and throw on fail, or use that for scoring?
                    result = inference.ScoredOutput(score=1.0, output=str(output))
                    yield [result]

                except Exception as e:
                    raise exceptions.InferenceRuntimeError(
                        f"Outlines generation error: {str(e)}",
                        original=e,
                        provider="outlines",
                    ) from e

        except Exception as e:
            raise exceptions.InferenceRuntimeError(
                f"Outlines setup error: {str(e)}", original=e, provider="outlines"
            ) from e

    @classmethod
    def get_schema_class(cls) -> type[OutlinesSchema] | None:
        """Return the OutlinesSchema class for structured output support.

        Returns:
          The OutlinesSchema class that supports strict schema constraints.
        """
        return OutlinesSchema

    def _parse_model_id(self, model_id: str) -> tuple[str, str]:
        """Parse model ID in format outlines(provider):model.

        Args:
          model_id: Model ID string like "outlines(transformers):microsoft/phi-3"

        Returns:
          Tuple of (provider, actual_model ID)

        Raises:
          InferenceConfigError: If model ID format is invalid.
        """
        match = re.match(r"^outlines\(([^)]+)\):(.+)$", model_id)
        if not match:
            raise exceptions.InferenceConfigError(
                f"Invalid Outlines model ID format: {model_id}. "
                "Expected format: outlines(provider):model"
            )

        provider = match.group(1)

        if provider not in SUPPORTED_PROVIDERS:
            supported_list = ", ".join(f'"{b}"' for b in SUPPORTED_PROVIDERS)
            raise exceptions.InferenceConfigError(
                f"Unsupported Outlines provider: {provider}. Supported providers: {supported_list}"
            )

        return provider, match.group(2)

    def _create_generator(self):
        """Create an Outlines generator using the configured provider and output type."""
        provider_model = self._create_provider_model()

        return Generator(provider_model, self._output_type)

    def _create_provider_model(self):
        """Creates the Outlines provider model."""

        provider_model = None

        try:
            if self._provider == "transformers":
                from transformers import AutoModelForCausalLM, AutoTokenizer

                provider_model = outlines.from_transformers(  # pyright: ignore[reportPrivateImportUsage]
                    AutoModelForCausalLM.from_pretrained(self._model_id),
                    AutoTokenizer.from_pretrained(self._model_id),
                )
        except ImportError as e:
            raise OutlinesProviderNotInstalledError(
                f"Outlines provider [{self._provider}] not installed"
            ) from e

        if not provider_model:
            raise NotImplementedError(f"Provider [{self._provider}] not implemented")

        return provider_model
