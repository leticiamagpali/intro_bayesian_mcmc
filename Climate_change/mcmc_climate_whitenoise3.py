#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep  9 22:40:04 2020

@author: letixa email = leticiamagpali@gmail.com
"""

# ----------------------------- MCMC ALGORITHM - CLIMATE CHANGE ------------------------------------------- #

# What is our question == was there significant climate change between the years 1900 and 2019?

# Importing packages
import numpy as np
import csv
from scipy.special import gamma

#Defining our data and output storage:
climate = np.array([13.9, 13.84, 13.7, 13.61, 13.5, 13.71, 13.77, 13.6, 13.56, 13.52, 13.56, 13.57, 13.64, 13.65, 13.84, 13.88, 13.67, 13.56, 13.72, 13.73, 13.74, 13.82, 13.73, 13.75, 13.74, 13.79, 13.91, 13.8, 13.81, 13.65, 13.85, 13.9, 13.83, 13.7, 13.86, 13.79, 13.84, 13.96, 13.97, 13.97, 14.11, 14.18, 14.05, 14.07, 14.2, 14.08, 13.93, 13.96, 13.89, 13.89, 13.82, 13.93, 14.01, 14.07, 13.85, 13.85, 13.79, 14.05, 14.08, 14.03, 13.98, 14.06, 14.05, 14.07, 13.8, 13.89, 13.95, 13.98, 13.93, 14.07, 14.03, 13.91, 14.01, 14.15, 13.92, 13.99, 13.9, 14.17, 14.07, 14.16, 14.27, 14.33, 14.13, 14.31, 14.16, 14.11, 14.18, 14.33, 14.4, 14.29, 14.44, 14.41, 14.21, 14.23, 14.31, 14.44, 14.33, 14.47, 14.62, 14.39, 14.4, 14.53, 14.62, 14.61, 14.54, 14.66, 14.61, 14.63, 14.51, 14.63, 14.69, 14.57, 14.61, 14.64, 14.73, 14.86, 14.98, 14.89, 14.82, 14.96]) #temperaturas anuais
n_year = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119]) #anos de 1900 a 2019, indexados de 0 a 119

#path to output directory:
outfile = "mcmc_climate_whitenoise3.txt"
logfile = open(outfile, 'w', newline='')
results_MCMC = csv.writer(logfile, delimiter= '\t')
results_MCMC.writerow (["iteration", "posterior", "likelihood", "prior", "mu", "std"])
logfile.flush() #this will tell python to write to the file whenever it is being stated in the code

# DEFINING FUNCTIONS --------------------------------------------------------------------------------- #

# Step 1 - Propose new values for our parameters

def sliding_window(x, windowsize):
    lower = x - 0.5 * windowsize
    upper = x + 0.5 * windowsize
    new_parameter = np.random.uniform(lower,upper) #random uniform function
    log_hastings_ratio = 0
    return new_parameter, log_hastings_ratio

# Step 2 - Calculating prior probabilities

# Priors to mu: mu is a value between temperature extremes in earth in the last 500 million years

def log_pdf_uniform(mean,a,b):
    m = np.array(mean) # array = lista de números tipo float
    if np.max(m) < b and np.min(m) > a:
        # create list of lik values of length n_items
        try: 
            n_items = len(m)
        except:
            n_items = 1
        loglik_mu = [ - np.log(b - a)] * n_items #esse código gera uma lista de lokliks
        loglik_mu_total = np.sum(loglik_mu) #aí aqui você soma eles
    else:
        loglik_mu_total = -np.inf
    return loglik_mu_total

# Priors to sigma
def log_pdf_gamma(sigma,a,b):
    sig = np.array(sigma)
    loglik_sig = a * np.log(b) - np.log(gamma(a)) + (a - 1) * np.log(sig) - b * sig   
    loglik_sig_total = np.sum(loglik_sig) # sum up loglik values to get lik of whole data
    return loglik_sig_total

#Priors to slope 
def log_pdf_normal(slope, sig, mu):
    sl = np(slope)
    logliks = -np.log(sig*(np.sqrt(2*np.pi))) + (-0.5 * (((sl - mu) / sig)**2))
    logliks_total = np.sum(logliks)
    return logliks_total

# Step 3 - PDF for posterior likelihood of the data - white noise model
def log_white_noise(climate, mu_0, sig, slope, time):
    cl = np.array(climate)
    loglik_climate = -np.log(sig*(np.sqrt(2*np.pi))) + (-0.5 * (((cl - (mu_0 + slope * time)) / sig)**2))
    loglik_climate_total = sum(loglik_climate)
    return loglik_climate_total

# MCMC SETTINGS ------------------------------------------------------------------------------------------------ #

# Defining current/initial parameters
current_mu = 13.9
current_sig = (climate[1] - climate[0])
current_slope = 0

# boundaries of the uniform prior on mu
minMu = -10
maxMu = 40
# shape and rate parameters of the gamma prior on sigma
shapeSig = 2
rateSig = 1
# mu and sigma for prior on slope
slope_mu = 0
slope_sigma = 0.15

#Initial likelihoods and priors
current_lik = log_pdf_normal(climate, current_mu, current_sig, current_slope)
current_prior = log_pdf_uniform(current_mu, minMu, maxMu) + log_pdf_gamma(current_sig, shapeSig, rateSig) + log_pdf_normal(current_slope, slope_mu, slope_sigma)
current_posterior = current_lik + current_prior

# MCMC run settings -------------------------------------------------------------------------------------------- #
n_iterations = 1000000
sampling_freq = 1000 # write to file every n iterations
print_freq = 50000 # print to screen every n iterations
# Below we define the window sizes for our updating function. These are values you can (and should) fine tune to reach better convergence.
windowsize_mu = 20
windowsize_sig = 1
windowsize_slope = 0.2
window_size_update_mu = 0.1
window_size_update_sig = 0.01 # o quanto você vai variar dentro do window size
window_size_update_sigma = 0.0001

# MCMC for loop ------------------------------------------------------------------------------------------------ #
for iteration in range(n_iterations):
    #propor novos parametros:
    new_mu, hastings_ratio_mu = sliding_window(current_mu, windowsize_mu)
    new_sig, hastings_ratio_sig = sliding_window(current_sig, windowsize_sig)
    new_slope, hastings_ratio_slope = sliding_window(current_slope, windowsize_slope)
    new_sig = abs(new_sig) #sigma cannot be negative
    hastings_ratio = hastings_ratio_mu + hastings_ratio_sig
    #calculating new posteriors inside the loop:
    new_lik = log_pdf_normal(climate, new_mu, new_sig)
    new_prior = log_pdf_uniform(new_mu, minMu, maxMu) + log_pdf_gamma(new_sig, shapeSig, rateSig) + log_pdf_normal(new_slope, slope_mu, slope_sigma)
    new_posterior = new_lik + new_prior
    
# ACCEPTANCE CONTITIONS ---------------------------------------------------------------------------------------- #

    posterior_ratio = new_posterior - current_posterior 
    # acceptance ratio == posterior ratio
    r = posterior_ratio + hastings_ratio
    if r > 1: 
        r = 1
    # draw a random number between 0 and 1
    u = np.random.uniform(0,1)
    if np.log(u) <= r:
        # if new state accepted, set current parameters to new ones:
        current_mu = new_mu
        current_sig = new_sig
        current_lik = new_lik
        current_prior = new_prior
        current_posterior = new_posterior
    #Printing the results    
    if iteration%print_freq == 0:
    #printar quando for 100 iterações, 200 iterações etc
    # print to screen (% indicates the modulo operation: https://en.wikipedia.org/wiki/Modulo_operation)
    # this prints only when the remainder of the division is 0, i.e. when `iteration` is a multiple of `print_freq`)
        print(iteration,current_posterior,current_lik, current_prior, current_mu, current_sig)
    #How to save to file:
    if iteration%sampling_freq == 0:
    #se o número de iterações for múltiplo de 100
        results_MCMC.writerow([iteration, current_posterior, current_prior, current_lik, current_mu, current_sig])
        logfile.flush() #this will tell python to write to the file whenever it is being stated in the code 