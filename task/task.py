import logging
from common.registry import Registry


@Registry.register_task('base')
class BaseTask:
    '''
    Register BaseTask, currently support TSC task.
    '''
    def __init__(self, trainer):
        self.trainer = trainer

    def run(self):
        raise NotImplementedError

    def _process_error(self, e):
        e_str = str(e)
        if (
            "find_unused_parameters" in e_str
        ):
            for name, parameter in self.trainer.agents.model.named_parameters():
                if parameter.requires_grad and parameter.grad is None:
                    logging.warning(
                        f"Parameter {name} has no gradient. Consider removing it from the model."
                    )
