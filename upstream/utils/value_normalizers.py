import torch
import numpy as np

class WelfordValueNormalizer:
    def __init__(self, device=torch.device("cpu"), epsilon=1e-8, min_var=1e-2):
        self.device = device
        self.epsilon = epsilon
        self.min_var = min_var


        self.running_mean = torch.zeros(1, device=device)
        self.running_var = torch.ones(1, device=device)
        self.count = torch.zeros(1, device=device)

    def _get_stats(self):
        mean = self.running_mean
        var = self.running_var.clamp(min=self.min_var)
        return mean, var

    def update(self, values):

        if type(values) is np.ndarray:
            values = torch.from_numpy(values).to(self.device).float()



        flat_values = values.reshape(-1)


        batch_mean = flat_values.mean()
        batch_var = flat_values.var(unbiased=False)
        batch_count = flat_values.shape[0]


        delta = batch_mean - self.running_mean
        total_count = self.count + batch_count

        self.running_mean = self.running_mean + delta * batch_count / total_count


        m_a = self.running_var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.count * batch_count / total_count
        self.running_var = M2 / total_count

        self.count = total_count

    def normalize(self, values, update=True):

        if type(values) is np.ndarray:
            values = torch.from_numpy(values).to(self.device).float()


        if update:
            self.update(values)


        mean, var = self._get_stats()



        return (values - mean) / torch.sqrt(var + self.epsilon)

    def denormalize(self, normalized_values):

        was_numpy = type(normalized_values) is np.ndarray
        if was_numpy:
            normalized_values = torch.from_numpy(normalized_values).to(self.device).float()


        mean, var = self._get_stats()



        denormalized_values = normalized_values * torch.sqrt(var + self.epsilon) + mean


        if was_numpy:
            denormalized_values = denormalized_values.cpu().numpy()

        return denormalized_values


class EMAValueNormalizer:
    def __init__(self, device=torch.device("cpu"), beta=0.99999, epsilon=1e-5, min_var=1e-2):
        self.device = device
        self.beta = beta
        self.epsilon = epsilon
        self.min_var = min_var


        self.running_mean = torch.zeros(1, device=device)
        self.running_mean_sq = torch.zeros(1, device=device)
        self.debiasing_term = torch.zeros(1, device=device)

    def _get_stats(self):
        mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        var = (self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)) - (mean ** 2)
        var = var.clamp(min=self.min_var)
        return mean, var

    def update(self, values):

        if type(values) is np.ndarray:
            values = torch.from_numpy(values).to(self.device).float()



        flat_values = values.reshape(-1)


        batch_mean = flat_values.mean()
        batch_mean_sq = (flat_values ** 2).mean()


        self.running_mean = self.beta * self.running_mean + (1.0 - self.beta) * batch_mean
        self.running_mean_sq = self.beta * self.running_mean_sq + (1.0 - self.beta) * batch_mean_sq
        self.debiasing_term = self.beta * self.debiasing_term + (1.0 - self.beta)

    def normalize(self, values, update=True):

        if type(values) is np.ndarray:
            values = torch.from_numpy(values).to(self.device).float()


        if update:
            self.update(values)


        mean, var = self._get_stats()



        return (values - mean) / torch.sqrt(var)

    def denormalize(self, normalized_values):

        was_numpy = type(normalized_values) is np.ndarray
        if was_numpy:
            normalized_values = torch.from_numpy(normalized_values).to(self.device).float()


        mean, var = self._get_stats()



        denormalized_values = normalized_values * torch.sqrt(var) + mean


        if was_numpy:
            denormalized_values = denormalized_values.cpu().numpy()

        return denormalized_values



def create_value_normalizer(normalizer_type="ema", **kwargs):
    if normalizer_type.lower() == "welford":
        return WelfordValueNormalizer(**kwargs)
    elif normalizer_type.lower() == "ema":
        return EMAValueNormalizer(**kwargs)
    else:
        raise ValueError(f"Unknown normalizer type: {normalizer_type}. Choose 'welford' or 'ema'.")
