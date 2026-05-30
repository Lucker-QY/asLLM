from .task import BaseTask
from common.registry import Registry


@Registry.register_task("llm_tsc")
class LLMTSCTask(BaseTask):
    """Task wrapper for the LLM-as-controller test run."""

    def run(self):
        try:
            if Registry.mapping['model_mapping']['setting'].param['run_model']:
                self.trainer.run()
        except RuntimeError as e:
            self._process_error(e)
            raise e
