
import torch
import torch.nn as nn
from torch.distributions import Categorical
from networks.modules.rnn import GRUModule

from utils.env_tools import get_shape_from_obs_space

def _orthogonal_init(layer, gain=1.0, bias_const=0.0):
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain)
        nn.init.constant_(layer.bias, bias_const)
    elif isinstance(layer, nn.LayerNorm):
        nn.init.constant_(layer.weight, 1.0)
        nn.init.constant_(layer.bias, 0.0)

class Actor(nn.Module):
    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):

        super(Actor, self).__init__()
        self.hidden_size = args.hidden_size
        self.use_rnn = args.use_rnn

        self.rnn_layers = args.rnn_layers
        self.fc_layers = args.fc_layers
        self.use_feature_normalization = args.use_feature_normalization
        self.actor_gain = args.actor_gain

        obs_shape = get_shape_from_obs_space(obs_space)
        obs_dim = obs_shape[0]

        action_type = action_space.__class__.__name__
        if action_type == "Discrete":
            self.action_dim = action_space.n
        else:
            raise NotImplementedError("Only discrete action space is supported")


        if self.use_feature_normalization:
            self.feature_norm = nn.LayerNorm(obs_dim)


        layers = []
        in_dim = obs_dim
        for _ in range(self.fc_layers):
            layers += [
                nn.Linear(in_dim, self.hidden_size),
                nn.ReLU(),
                nn.LayerNorm(self.hidden_size),
            ]
            in_dim = self.hidden_size
        self.mlp = nn.Sequential(*layers)


        if self.use_rnn:
            self.rnn = GRUModule(self.hidden_size,
                                 self.hidden_size,
                                 num_layers=self.rnn_layers)


        self.output = nn.Linear(self.hidden_size, self.action_dim)

        self.apply(lambda module: _orthogonal_init(module, gain=nn.init.calculate_gain('relu')))
        _orthogonal_init(self.output, gain=self.actor_gain)


        self.to(device)

    def forward(self, x, rnn_states=None, masks=None):
        if self.use_rnn and (rnn_states is None or masks is None):
            raise ValueError("rnn_states and masks must be provided when use_rnn=True")

        if self.use_feature_normalization:
            x = self.feature_norm(x)

        x = self.mlp(x)
        if self.use_rnn:
            x, rnn_states_out = self.rnn(x, rnn_states, masks)
        else:
            rnn_states_out = None
        logits = self.output(x)

        return logits, rnn_states_out

    def get_actions(self, obs, rnn_states=None, masks=None, available_actions=None, deterministic=False):

        logits, rnn_states_out = self.forward(obs, rnn_states, masks)


        if available_actions is not None:

            logits[available_actions == 0] = -1e10

        if deterministic:
            actions = torch.argmax(logits, dim=-1, keepdim=True)
            action_log_probs = None
        else:

            action_dist = Categorical(logits=logits)
            actions = action_dist.sample().unsqueeze(-1)
            action_log_probs = action_dist.log_prob(actions.squeeze(-1)).unsqueeze(-1)

        return actions, action_log_probs, rnn_states_out

    def evaluate_actions(self, obs, actions, rnn_states=None, masks=None, available_actions=None):
        logits, rnn_states_out = self.forward(obs, rnn_states, masks)

        if available_actions is not None:

            logits[available_actions == 0] = -1e10

        action_dist = Categorical(logits=logits)
        action_log_probs = action_dist.log_prob(actions.squeeze(-1)).unsqueeze(-1)
        dist_entropy = action_dist.entropy().unsqueeze(-1)

        return action_log_probs, dist_entropy, rnn_states_out

class Critic(nn.Module):
        def __init__(self, args, centralized_obs_space, device=torch.device("cpu")):
            super(Critic, self).__init__()
            self.hidden_size = args.hidden_size
            self.use_rnn = args.use_rnn
            self.use_feature_normalization = args.use_feature_normalization
            self.rnn_layers = args.rnn_layers
            self.fc_layers = args.fc_layers

            cent_obs_shape = get_shape_from_obs_space(centralized_obs_space)
            cent_obs_dim = cent_obs_shape[0]


            if self.use_feature_normalization:
                self.feature_norm = nn.LayerNorm(cent_obs_dim)


            layers = []
            in_dim = cent_obs_dim
            for _ in range(self.fc_layers):
                layers += [
                    nn.Linear(in_dim, self.hidden_size),
                    nn.ReLU(),
                    nn.LayerNorm(self.hidden_size),
                ]
                in_dim = self.hidden_size
            self.mlp = nn.Sequential(*layers)


            if self.use_rnn:
                self.rnn = GRUModule(self.hidden_size,
                                     self.hidden_size,
                                     num_layers=self.rnn_layers)


            self.output = nn.Linear(self.hidden_size, 1)


            self.apply(lambda module: _orthogonal_init(module, gain=nn.init.calculate_gain('relu')))
            _orthogonal_init(self.output, gain=1.0)

            self.to(device)

        def forward(self, x, rnn_states=None, masks=None):

            if self.use_rnn and (rnn_states is None or masks is None):
                raise ValueError("rnn_states and masks must be provided when use_rnn=True")

            if self.use_feature_normalization:
                x = self.feature_norm(x)

            x = self.mlp(x)

            if self.use_rnn:
                x, rnn_states_out = self.rnn(x, rnn_states, masks)
            else:
                rnn_states_out = None

            values = self.output(x)

            return values, rnn_states_out
