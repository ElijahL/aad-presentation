import numpy as np
import pandas as pd
import math
from scipy.stats import norm
import torch
from dataclasses import dataclass
import time


@dataclass
class OptionResult:
    method: str = None
    price: float = .0
    delta: float = .0
    vega: float = .0
    rho: float = .0
    theta: float = .0
    time_taken: float = .0

def calc_d12(S, K, r, sigma, T):
    d1 = (np.log(S/K) + (r + sigma**2/2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def calc_bsm_price(S, K, r, sigma, T, option_type='call'):
    if any(param <= 0 for param in [S, K, r, sigma, T]):
        raise ValueError("All input parameters must be positive.")
    
    d1, d2 = calc_d12(S, K, r, sigma, T)
    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    elif option_type == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    
    return price

def calc_bsm_delta(S, K, r, sigma, T, option_type='call'):
    d1, _ = calc_d12(S, K, r, sigma, T)
    if option_type.lower() == 'call':
        return norm.cdf(d1)
    elif option_type.lower() == 'put':
        return -norm.cdf(-d1)

def calc_bsm_gamma(S, K, r, sigma, T, option_type='call'): 
    d1, _ = calc_d12(S, K, r, sigma, T)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))

def calc_bsm_vega(S, K, r, sigma, T, option_type='call'):
    d1, _ = calc_d12(S, K, r, sigma, T)
    factor = (1 if option_type.lower() == 'call' else 0)
    return norm.cdf(d1) - factor
    
def calc_bsm_theta(S, K, r, sigma, T, option_type='call'):
    d1, d2 = calc_d12(S, K, r, sigma, T)
    theta = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if option_type == 'call':
        theta += -r * K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        theta += r * K * np.exp(-r * T) * norm.cdf(-d2)
    return 0.01 * theta

def calc_bsm_rho(S, K, r, sigma, T, option_type='call'):
    _, d2 = calc_d12()
    rho = K * T * np.exp(-r * T)
    if option_type.lower() == 'call':
        return 0.01 * rho * norm.cdf(d2)
    elif option_type.lower() == 'put':
        return -0.01 * rho * norm.cdf(-d2)

def calc_bsm_option_result(S, K, r, sigma, T, option_type='call'):
    """
    Same functions as above but running together to avoid recalculation of d12
    """
    if any(param <= 0 for param in [S, K, r, sigma, T]):
        raise ValueError("All input parameters must be positive.")
    
    start_time = time.time()
    d1, d2 = calc_d12(S, K, r, sigma, T)
    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r*T) * norm.cdf(d2)
    elif option_type == "put":
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    delta = None
    if option_type.lower() == 'call':
        delta =  norm.cdf(d1)
    elif option_type.lower() == 'put':
        delta = -norm.cdf(-d1)
 
    # gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T)

    theta = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if option_type == 'call':
        theta += -r * K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == 'put':
        theta += r * K * np.exp(-r * T) * norm.cdf(-d2)

    rho = K * T * np.exp(-r * T)
    if option_type.lower() == 'call':
        rho *= norm.cdf(d2)
    elif option_type.lower() == 'put':
        rho *= -norm.cdf(-d2)    
    
    time_taken = time.time() - start_time

    return OptionResult(
        method='BSM',
        price=price,
        delta=delta,
        vega=vega,
        rho=rho,
        theta=theta,
        time_taken=time_taken,
    )

def calc_mc_price(S, K, r, sigma, T, option_type='call', N=1_000): 
    z = np.random.randn(N)
    drift = (r - .5 * sigma ** 2) * T
    diffusion = sigma * np.sqrt(T) * z
    ST = S * np.exp(drift + diffusion)

    if option_type.lower() == 'call':
        payoff = np.maximum(ST - K, 0)
    elif option_type.lower() == 'put':
        payoff = np.maximum(K - ST, 0)

    disc = np.exp(-r * T)
    discounted_payoffs = disc * payoff
    price = discounted_payoffs.mean()
    return price

def calc_mc_price_and_greeks(S, K, r, sigma, T, option_type='call', N=1_000):
    bump = 1e-3
    start_time = time.time()
    price = calc_mc_price(S, K, r, sigma, T, option_type, N)

    # delta_up = calc_mc_price(S + bump, K, r, sigma, T, option_type, N)
    # delta_dn = calc_mc_price(S - bump, K, r, sigma, T, option_type, N)
    # delta = (delta_up - delta_dn) / (2 * bump)
    delta = (calc_mc_price(S + bump, K, r, sigma, T, option_type, N) - price) / bump

    vega = (calc_mc_price(S, K, r, sigma + bump, T, option_type, N) - price) / bump
    rho = (calc_mc_price(S, K, r + bump, sigma, T, option_type, N) - price) / bump
    theta = (calc_mc_price(S, K, r, sigma, T + bump, option_type, N) - price) / bump
    time_taken = time.time() - start_time
    return OptionResult(
        method='MC',
        price=price,
        delta=delta,
        vega=vega,
        rho=rho,
        theta=theta,
        time_taken=time_taken,
    )

def calc_mc_price_aad(S, K, r, sigma, T, option_type='call', N=1_000, device='cpu'): 
    start_time = time.time()
    
    S0_t = torch.tensor(float(S), requires_grad=True, device=device)
    sigma_t = torch.tensor(float(sigma), requires_grad=True, device=device)
    r_t = torch.tensor(float(r), requires_grad=True, device=device)
    T_t = torch.tensor(float(T), requires_grad=True, device=device)
    K_t = torch.tensor(float(K), requires_grad=False, device=device)
    
    z = torch.randn(N, device=device)
    
    # simulate terminal stock price using geometric Brownian motion
    # S_T = S0 * exp((r - 0.5 sigma^2) T + sigma sqrt(T) Z)
    drift = (r_t - .5 * sigma_t**2) * T_t
    diffusion = sigma_t * torch.sqrt(T_t) * z
    ST = S0_t * torch.exp(drift + diffusion)
    
    # payoff
    if option_type.lower() == 'call':
        payoff = torch.clamp(ST - K_t, min=0.0)
    elif option_type.lower() == 'put':
        payoff = torch.clamp(K_t - ST, min=0.0)
    
    # discounted expected payoff (price)
    disc = torch.exp(-r_t * T_t)
    discounted_payoffs = disc * payoff
    price = discounted_payoffs.mean()
    
    # backprop to compute gradients (Greeks)
    price.backward()

    time_taken = time.time() - start_time
 
    return OptionResult(
        method='AAD',
        price=price.item(),
        delta=S0_t.grad and S0_t.grad.item(),
        vega=sigma_t.grad and sigma_t.grad.item(),
        rho=r_t.grad and r_t.grad.item(),
        theta=T_t.grad and T_t.grad.item(),
        time_taken=time_taken,
    )


def main():
    # Parameters
    S = 100        # Initial stock price
    K = 100         # Strike price
    T = .5           # Time to maturity in years
    r = 0.01        # Risk-free rate
    sigma = 0.25     # Volatility
    N = 2_000_000

    bsm_res = calc_bsm_option_result(S, K, r, sigma, T)
    mc_res = calc_mc_price_and_greeks(S, K, r, sigma, T, N=N)
    mc_aad_res = calc_mc_price_aad(S, K, r, sigma, T, N=N)
    df = pd.DataFrame([
        bsm_res.__dict__,
        mc_res.__dict__,
        mc_aad_res.__dict__,
    ])
    print(df.to_string())



if __name__ == "__main__":
    main()
