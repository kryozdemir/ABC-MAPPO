import numpy as np
import torch

from utils.env_tools import get_shape_from_obs_space, get_shape_from_act_space
from utils.transform_tools import flatten_time_batch, to_tensor

def _transform_data(data_np: np.ndarray, device: torch.device, sequence_first: bool = False) -> torch.Tensor:
    if sequence_first:

        return to_tensor(data_np, device=device, copy=True)
    else:


        reshaped_data = data_np.transpose(1, 2, 0, 3).reshape(-1, *data_np.shape[3:])
        return to_tensor(reshaped_data, device=device, copy=True)

class RolloutStorage:
    def __init__(self, args, n_agents, obs_space, action_space, state_space, device='cpu'):
        self.n_steps = args.n_steps
        self.n_rollout_threads = args.n_rollout_threads
        self.n_agents = n_agents
        self.use_rnn = args.use_rnn
        self.num_rnn_layers = args.rnn_layers
        self.hidden_size = args.hidden_size
        self.is_fp_state = (args.state_type == "FP")
        self.device = torch.device(device)


        self.step = 0



        obs_shape = get_shape_from_obs_space(obs_space)
        action_shape = get_shape_from_act_space(action_space)
        state_shape = get_shape_from_obs_space(state_space)


        self.obs = np.zeros((self.n_steps + 1, self.n_rollout_threads, n_agents, *obs_shape), dtype=np.float32)
        self.rewards = np.zeros((self.n_steps, self.n_rollout_threads, n_agents, 1), dtype=np.float32)
        self.actions = np.zeros((self.n_steps, self.n_rollout_threads, n_agents, action_shape), dtype=np.int64)
        self.action_log_probs = np.zeros((self.n_steps, self.n_rollout_threads, n_agents, 1), dtype=np.float32)
        self.values = np.zeros((self.n_steps + 1, self.n_rollout_threads, n_agents, 1), dtype=np.float32)
        self.masks = np.ones((self.n_steps + 1, self.n_rollout_threads, n_agents, 1), dtype=np.float32)
        self.active_masks = np.ones((self.n_steps + 1, self.n_rollout_threads, n_agents, 1), dtype=np.float32)
        self.truncated = np.zeros((self.n_steps + 1, self.n_rollout_threads, n_agents, 1), dtype=np.bool_)


        if self.is_fp_state:
            self.agent_state = np.zeros(
                (self.n_steps + 1, self.n_rollout_threads, n_agents, *state_shape),
                dtype=np.float32)
            if self.use_rnn:
                self.agent_critic_rnn = np.zeros(
                    (self.n_steps + 1, self.n_rollout_threads, n_agents, self.num_rnn_layers, self.hidden_size),
                    dtype=np.float32)
        else:
            self.env_state = np.zeros((self.n_steps + 1, self.n_rollout_threads, *state_shape), dtype=np.float32)
            if self.use_rnn:
                self.env_critic_rnn = np.zeros(
                    (self.n_steps + 1, self.n_rollout_threads, self.num_rnn_layers, self.hidden_size),
                    dtype=np.float32)


        if action_space.__class__.__name__ == "Discrete":
            self.available_actions = np.ones((self.n_steps+1, self.n_rollout_threads, n_agents, action_space.n), dtype=np.float32)
        else:
            self.available_actions = None


        if self.use_rnn:

            self.actor_rnn_states = np.zeros(
                (self.n_steps + 1, self.n_rollout_threads, n_agents, self.num_rnn_layers, self.hidden_size),
                dtype=np.float32)
        else:
            self.actor_rnn_states = None


        self.returns = np.zeros((self.n_steps + 1, self.n_rollout_threads, n_agents, 1), dtype=np.float32)
        self.advantages = np.zeros((self.n_steps, self.n_rollout_threads, n_agents, 1), dtype=np.float32)

    def for_agent(self, idx: int):
        from buffers.agent_rollout_view import AgentRolloutView

        if not 0 <= idx < self.n_agents:
            raise IndexError(f"Agent index {idx} out of range [0, {self.n_agents})")
        return AgentRolloutView(self, idx)

    def get_state(self, t=slice(None), *, replicate=False):

        if hasattr(self, "env_state"):
            s = self.env_state[t]
            if not replicate:
                return s


            s = np.expand_dims(s, axis=-2)

            shape = s.shape[:-2] + (self.n_agents, s.shape[-1])
            return np.broadcast_to(s, shape)

        return self.agent_state[t]

    def get_critic_rnn(self, t=slice(None), *, replicate=False):
        if not self.use_rnn:
            return None

        if hasattr(self, "env_critic_rnn"):
            h = self.env_critic_rnn[t]
            if not replicate:
                return h


            h = np.expand_dims(h, axis=-3)

            shape = h.shape[:-3] + (self.n_agents, h.shape[-2], h.shape[-1])
            return np.broadcast_to(h, shape)


        return self.critic_rnn_states[t]

    def insert(self, obs, global_state, actions,
        action_log_probs, values, rewards,
        masks, truncates, actor_rnn_states=None, critic_rnn_states=None,
        active_masks=None, available_actions=None):
        self.obs[self.step + 1] = obs.copy()


        if self.is_fp_state:
            self.agent_state[self.step + 1] = global_state.copy()
        else:
            self.env_state[self.step + 1] = global_state.copy()


        self.actions[self.step] = actions.copy()
        self.action_log_probs[self.step] = action_log_probs.copy()
        self.values[self.step] = values.copy()
        self.rewards[self.step] = rewards.copy()
        self.masks[self.step + 1] = masks.copy()
        self.truncated[self.step + 1] = truncates.copy()

        if self.use_rnn:
            self.actor_rnn_states[self.step + 1] = actor_rnn_states.copy()


            if self.is_fp_state:

                self.agent_critic_rnn[self.step + 1] = critic_rnn_states.copy()
            else:



                self.env_critic_rnn[self.step + 1] = critic_rnn_states[:, 0].copy()

        if active_masks is not None:
            self.active_masks[self.step + 1] = active_masks.copy()

        if available_actions is not None:
            self.available_actions[self.step + 1] = available_actions.copy()

        self.step += 1

    def compute_returns_and_advantages(self, next_values, gamma=0.99, lambda_=0.95, use_gae=True):

        self.values[-1] = next_values


        advantages = np.zeros_like(self.rewards)
        returns = np.zeros_like(self.returns)

        if use_gae:

            gae = 0
            for step in reversed(range(self.n_steps)):

                adjusted_rewards = self.rewards[step].copy()


                truncated_mask = (self.masks[step + 1] == 0) & (self.truncated[step + 1] == 1)
                if np.any(truncated_mask):

                    adjusted_rewards[truncated_mask] += gamma * self.values[step + 1][truncated_mask]


                delta = (
                    adjusted_rewards +
                    gamma * self.values[step + 1] * self.masks[step + 1] -
                    self.values[step]
                )


                gae = delta + gamma * lambda_ * self.masks[step + 1] * gae
                advantages[step] = gae


            returns[:-1] = advantages + self.values[:-1]
            returns[-1] = next_values

        else:

            returns[-1] = next_values
            for step in reversed(range(self.n_steps)):

                adjusted_rewards = self.rewards[step].copy()


                truncated_mask = (self.masks[step + 1] == 0) & (self.truncated[step + 1] == 1)


                if np.any(truncated_mask):
                    adjusted_rewards[truncated_mask] += gamma * returns[step + 1][truncated_mask]


                returns[step] = adjusted_rewards + gamma * returns[step + 1] * self.masks[step + 1]


            advantages = returns[:-1] - self.values[:-1]


        self.returns = returns



        adv_mean = advantages.mean()
        adv_std = advantages.std()
        self.advantages = (advantages - adv_mean) / (adv_std + 1e-8)

        return self.advantages, self.returns

    def after_update(self):
        self.obs[0] = self.obs[-1].copy()


        if hasattr(self, "env_state"):
            self.env_state[0] = self.env_state[-1].copy()
        else:
            self.agent_state[0] = self.agent_state[-1].copy()

        self.masks[0] = self.masks[-1].copy()
        self.active_masks[0] = self.active_masks[-1].copy()
        self.truncated[0] = self.truncated[-1].copy()


        if self.use_rnn:
            self.actor_rnn_states[0] = self.actor_rnn_states[-1].copy()


            if hasattr(self, "env_critic_rnn"):
                self.env_critic_rnn[0] = self.env_critic_rnn[-1].copy()
            else:
                self.agent_critic_rnn[0] = self.agent_critic_rnn[-1].copy()

        if self.available_actions is not None:
            self.available_actions[0] = self.available_actions[-1].copy()


        self.step = 0

    def get_minibatches(self, num_mini_batch, mini_batch_size=None):
        if self.use_rnn:
            raise ValueError("RNN is enabled, cannot use get_minibatches")

        batch_size = self.n_steps * self.n_rollout_threads * self.n_agents

        if mini_batch_size is None:
            mini_batch_size = batch_size // num_mini_batch


        batch_inds = np.random.permutation(batch_size)



        data = {
            'obs': self.obs[:-1].reshape(-1, *self.obs.shape[3:]),
            'actions': self.actions.reshape(-1, self.actions.shape[-1]),
            'values': self.values[:-1].reshape(-1, 1),
            'returns': self.returns[:-1].reshape(-1, 1),
            'masks': self.masks[:-1].reshape(-1, 1),
            'active_masks': self.active_masks[:-1].reshape(-1, 1),
            'old_action_log_probs': self.action_log_probs.reshape(-1, 1),
            'advantages': self.advantages.reshape(-1, 1),
        }


        state_data = self.get_state(slice(0, self.n_steps), replicate=True)
        data['global_state'] = state_data.reshape(-1, state_data.shape[-1])


        if self.available_actions is not None:
            data['available_actions'] = self.available_actions[:-1].reshape(-1, self.available_actions.shape[-1])


        start_ind = 0
        for _ in range(num_mini_batch):
            end_ind = min(start_ind + mini_batch_size, batch_size)
            if end_ind - start_ind < 1:
                continue

            batch_inds_subset = batch_inds[start_ind:end_ind]

            batch = {
                key: to_tensor(data[key][batch_inds_subset], device=self.device, copy=True)
                for key in data.keys()
            }


            yield (
                batch['obs'],
                batch['global_state'],
                None,
                None,
                batch['actions'],
                batch['values'],
                batch['returns'],
                batch['masks'],
                batch['active_masks'],
                batch['old_action_log_probs'],
                batch['advantages'],
                batch['available_actions'] if 'available_actions' in batch else None
            )

            start_ind = end_ind

    def get_minibatches_seq_first(self, num_mini_batch = 1, data_chunk_length = 10):
        if not self.use_rnn:
            raise ValueError("RNN is not enabled, cannot use get_minibatches_seq_first")

        total_steps = self.n_steps
        if total_steps < data_chunk_length:
            raise ValueError(f"n_steps ({total_steps}) must be >= data_chunk_length ({data_chunk_length})")


        rollout_threads = self.n_rollout_threads
        num_agents = self.n_agents
        total_agent_steps = total_steps * num_agents * rollout_threads
        max_data_chunks = total_agent_steps // data_chunk_length


        num_mini_batch = min(num_mini_batch, max_data_chunks)
        mini_batch_size = max(1, max_data_chunks // num_mini_batch)



        data = {
            'obs': _transform_data(self.obs[:-1], self.device),
            'actions': _transform_data(self.actions, self.device),
            'values': _transform_data(self.values[:-1], self.device),
            'returns': _transform_data(self.returns[:-1], self.device),
            'masks': _transform_data(self.masks[:-1], self.device),
            'active_masks': _transform_data(self.active_masks[:-1], self.device),
            'old_action_log_probs': _transform_data(self.action_log_probs, self.device),
            'advantages': _transform_data(self.advantages, self.device),
        }

        if hasattr(self, "temperatures"):
            data["temperature"] = _transform_data(self.temperatures, self.device)



        data['global_state'] = _transform_data(
            self.get_state(slice(0, self.n_steps), replicate=True),
            self.device)


        if self.available_actions is not None:
            data['available_actions'] = _transform_data(self.available_actions[:-1], self.device)



        actor_rnn_states  =  self.actor_rnn_states[:-1].transpose(1, 2, 0, 3, 4).reshape(-1,
                                                                                      self.actor_rnn_states.shape[-2],
                                                                                      self.actor_rnn_states.shape[-1])

        critic_rnn_states = self.get_critic_rnn(slice(0, self.n_steps), replicate=True)
        critic_rnn_states =  critic_rnn_states.transpose(1, 2, 0, 3, 4).reshape(-1,
                                                                                critic_rnn_states.shape[-2],
                                                                                critic_rnn_states.shape[-1])

        data['actor_rnn_states'] = to_tensor(actor_rnn_states, device=self.device, copy=True)
        data['critic_rnn_states'] = to_tensor(critic_rnn_states, device=self.device, copy=True)


        all_starts = np.arange(0, total_agent_steps - data_chunk_length + 1, data_chunk_length)
        if len(all_starts) > max_data_chunks:
            all_starts = all_starts[:max_data_chunks]
        np.random.shuffle(all_starts)


        for batch_start in range(0, len(all_starts), mini_batch_size):
            batch_chunk_starts = all_starts[batch_start:batch_start + mini_batch_size]
            if not batch_chunk_starts.size:
                continue


            sequences = {key: [] for key in data.keys()}

            for start_idx in batch_chunk_starts:
                end_idx = start_idx + data_chunk_length


                for key in data.keys():
                    if key not in ['actor_rnn_states', 'critic_rnn_states']:
                        sequences[key].append(data[key][start_idx:end_idx])


                sequences['actor_rnn_states'].append(data['actor_rnn_states'][start_idx])
                sequences['critic_rnn_states'].append(data['critic_rnn_states'][start_idx])

            stack_dims = {
                'actor_rnn_states': 0,
                'critic_rnn_states': 0,
            }


            batch = {
                key: torch.stack(sequences[key], dim=stack_dims.get(key, 1))
                for key in sequences
            }

            T, N = data_chunk_length, mini_batch_size

            if "temperature" in batch:
                self.batch_temperature = flatten_time_batch(T, N, batch["temperature"])

            yield (
                flatten_time_batch(T, N, batch['obs']),
                flatten_time_batch(T, N, batch['global_state']),
                batch['actor_rnn_states'],
                batch['critic_rnn_states'],
                flatten_time_batch(T, N, batch['actions']),
                flatten_time_batch(T, N, batch['values']),
                flatten_time_batch(T, N, batch['returns']),
                flatten_time_batch(T, N, batch['masks']),
                flatten_time_batch(T, N, batch['active_masks']),
                flatten_time_batch(T, N, batch['old_action_log_probs']),
                flatten_time_batch(T, N, batch['advantages']),
                flatten_time_batch(T, N, batch['available_actions']) if 'available_actions' in batch else None
            )

