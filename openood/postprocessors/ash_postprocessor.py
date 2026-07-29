from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .base_postprocessor import BasePostprocessor


class ASHPostprocessor(BasePostprocessor):
    def __init__(self, config):
        super(ASHPostprocessor, self).__init__(config)
        self.args = self.config.postprocessor.postprocessor_args
        self.percentile = self.args.percentile
        self.args_dict = self.config.postprocessor.postprocessor_sweep

    @torch.no_grad()
    def postprocess(self, net: nn.Module, data: Any):
        output = net.forward_threshold(data, self.percentile)
        _, pred = torch.max(output, dim=1)
        energyconf = torch.logsumexp(output.data.cpu(), dim=1)
        return pred, energyconf

    @torch.no_grad()
    def postprocess_on_cached_feats(self, net, last_layer):
        output = net.threshold(last_layer, self.percentile)
        _, pred = torch.max(output, dim=1)
        pred = pred.detach().cpu().numpy()
        energyconf = torch.logsumexp(output.data.cpu(), dim=1)
        energyconf = energyconf.detach().cpu().numpy()
        return pred, energyconf

    def set_hyperparam(self, hyperparam: list):
        self.percentile = hyperparam[0]
        print(f'set percentile to {self.percentile}')

    def get_hyperparam(self):
        return self.percentile
