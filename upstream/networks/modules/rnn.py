import torch
import torch.nn as nn


class GRUModule(nn.Module):

    def __init__(self, input_dim, hidden_dim, num_layers = 1):
        super(GRUModule, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers


        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=False
            )


        self.gru_layer_norm = nn.LayerNorm(hidden_dim)


        for name, param in self.gru.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param, gain=1.4)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)


        nn.init.constant_(self.gru_layer_norm.weight, 1.0)
        nn.init.constant_(self.gru_layer_norm.bias, 0.0)

    def forward(self, x, rnn_states, masks):

        is_single_step = x.size(0) == rnn_states.size(0)

        if is_single_step:

            if __debug__:

                assert x.size(1) == self.input_dim, f"Expected input dimension {self.input_dim}, got {x.size(1)}"
            x = x.view(1, -1, self.input_dim)

            temp_states = (rnn_states.contiguous() * masks.view(-1, 1, 1))
            temp_states = temp_states.transpose(0, 1)
            x, rnn_states = self.gru(x, temp_states)
            x = x.squeeze(0)
            rnn_states = rnn_states.transpose(0, 1)
            return self.gru_layer_norm(x), rnn_states

        if __debug__:
            if not is_single_step:

                assert x.dim() == 2, f"Expected 2D input (T*B, input_dim), got {x.dim()}D"
                assert x.size(1) == self.input_dim, f"Expected input dimension {self.input_dim}, got {x.size(1)}"

            assert rnn_states.size(1) == self.num_layers, f"Expected {self.num_layers} RNN layers, got {rnn_states.size(1)}"
            assert rnn_states.size(2) == self.hidden_dim, f"Expected hidden dimension {self.hidden_dim}, got {rnn_states.size(2)}"





        batch_size = rnn_states.size(0)
        seq_len = x.size(0) // batch_size


        x = x.reshape(seq_len, batch_size, self.input_dim)
        masks = masks.view(seq_len, batch_size).contiguous()

        rnn_states = rnn_states.transpose(0, 1)








        has_zeros = ((masks[1:] == 0.0)
             .any(dim=-1)
             .nonzero()
             .squeeze())
        has_zeros = [has_zeros.item() + 1] if has_zeros.dim() == 0 else [(idx + 1) for idx in has_zeros.tolist()]
        has_zeros = [0] + has_zeros + [seq_len]


        outputs = []
        rnn_states = rnn_states.contiguous()
        for i in range(len(has_zeros) - 1):
            start_idx = has_zeros[i]
            end_idx = has_zeros[i + 1]


            temp_states = (rnn_states * masks[start_idx].view(1, -1, 1))


            out, rnn_states = self.gru(x[start_idx:end_idx], temp_states)
            outputs.append(out)


        x = torch.cat(outputs, dim=0)
        x = x.reshape(seq_len * batch_size, -1)
        x = self.gru_layer_norm(x)


        rnn_states = rnn_states.transpose(0, 1)

        return x, rnn_states


    def forward_old(self, x, rnn_states, masks):

        is_single_step = x.dim() == 2 and x.size(0) == rnn_states.size(0)

        if is_single_step:

            if __debug__:

                assert x.size(1) == self.input_dim, f"Expected input dimension {self.input_dim}, got {x.size(1)}"
            x = x.view(1, -1, self.input_dim)

        if __debug__:
            if not is_single_step:

                assert x.dim() == 3, f"Expected 3D input (T, B, input_dim), got {x.dim()}D"
                assert x.size(2) == self.input_dim, f"Expected input dimension {self.input_dim}, got {x.size(2)}"

            assert rnn_states.size(1) == self.num_layers, f"Expected {self.num_layers} RNN layers, got {rnn_states.size(1)}"
            assert rnn_states.size(2) == self.hidden_dim, f"Expected hidden dimension {self.hidden_dim}, got {rnn_states.size(2)}"

            batch_size = x.size(1)
            assert rnn_states.size(0) == batch_size, f"Batch size mismatch: x has {batch_size}, rnn_states has {rnn_states.size(0)}"

        rnn_states = rnn_states.transpose(0, 1)


        if is_single_step:

            temp_states = (rnn_states * masks.view(1, -1, 1)).contiguous()
            x, rnn_states = self.gru(x, temp_states)
            x = x.squeeze(0)
            rnn_states = rnn_states.transpose(0, 1)
            return self.gru_layer_norm(x), rnn_states





        seq_len, batch_size = x.shape[:2]

        masks = masks.view(seq_len, batch_size).contiguous()








        has_zeros = ((masks[1:] == 0.0)
             .any(dim=-1)
             .nonzero()
             .squeeze())
        has_zeros = [has_zeros.item() + 1] if has_zeros.dim() == 0 else [(idx + 1) for idx in has_zeros.tolist()]
        has_zeros = [0] + has_zeros + [seq_len]


        outputs = []
        for i in range(len(has_zeros) - 1):
            start_idx = has_zeros[i]
            end_idx = has_zeros[i + 1]


            temp_states = (rnn_states * masks[start_idx].view(1, -1, 1)).contiguous()


            out, rnn_states = self.gru(x[start_idx:end_idx], temp_states)
            outputs.append(out)


        x = torch.cat(outputs, dim=0)
        x = self.gru_layer_norm(x)


        rnn_states = rnn_states.transpose(0, 1)

        return x, rnn_states
