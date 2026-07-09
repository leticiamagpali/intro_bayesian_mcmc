#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep 10 23:56:58 2020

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
co2 = np.array([0.0, 0.0028913522341853636, 0.005660779242070019, 0.008526003764421532, 0.011138670548960106, 0.014056148611364432, 0.017304564931363748, 0.02110164171479007, 0.024759377537642405, 0.028399694922482153, 0.032240316903619115, 0.03617673711501734, 0.04074019807112979, 0.0455910527418791, 0.050023882074778696, 0.05453509061824145, 0.05930756501042876, 0.06388844380492888, 0.06770294014340716, 0.07088168763432387, 0.07464392878503327, 0.07772687808926794, 0.08073144526124172, 0.08357054195466021, 0.08669703410918991, 0.08829075928756956, 0.08951871055698354, 0.0914607906617922, 0.09278453941081997, 0.09423021230450324, 0.09531882251024736, 0.09707801910767515, 0.09943812955855375, 0.1021291761547091, 0.10546468092847042, 0.109314011322274, 0.1161504953744362, 0.12269958617875032, 0.12731530210906375, 0.1321661566446334, 0.13657285620826445, 0.14052669380995095, 0.1436706037363146, 0.14556914005793875, 0.14576944117460194, 0.1455255905945891, 0.14556912951009637, 0.14640517756987578, 0.1467099835737164, 0.14767666782939767, 0.14932264460707728, 0.1510034568203562, 0.1538599724809843, 0.15723902234634704, 0.1604177672220492, 0.16320460941482276, 0.16566922261595732, 0.16822963483699027, 0.17130387250618526, 0.17532737999803, 0.18245125765959905, 0.1883210544251894, 0.1948091820891772, 0.20008677105508027, 0.20603494541146394, 0.2102413391474983, 0.21950760638298805, 0.22473294241914923, 0.232649328974374, 0.24015639602252153, 0.2534984285133013, 0.2588718148482412, 0.2758454622135235, 0.29814024983496024, 0.3055166871782832, 0.30613501484117456, 0.3123879995728168, 0.32813369163429257, 0.3425643403761473, 0.356455034683665, 0.3747437309317141, 0.38653558649407804, 0.39163029260355575, 0.40575613489767637, 0.4209270668432598, 0.43356372434477125, 0.4461393335020463, 0.4624423967815022, 0.48422324189495597, 0.4983141491829664, 0.5085820232915611, 0.519729463094544, 0.5273585862023112, 0.5334200704541837, 0.5449942339511633, 0.5622813597383005, 0.5776613291343028, 0.5885213363955052, 0.6118698769829233, 0.6285214488461631, 0.6396688926039826, 0.653150364808498, 0.6719790533009063, 0.6944131984337626, 0.7081384973094139, 0.7248596159975391, 0.7431744599171959, 0.7570478995207013, 0.7756500672971073, 0.7890704931210706, 0.8102941830969431, 0.8296887869081332, 0.847733446140944, 0.8713257526201909, 0.8871933560410411, 0.9026843434240582, 0.9295865189224485, 0.9532977171462524, 0.9764859572100375, 1.0])
ozone = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.033204633204633204, 0.06640926640926641, 0.09961389961389962, 0.13281853281853281, 0.16602316602316602, 0.18146718146718147, 0.21235521235521235, 0.24324324324324326, 0.26640926640926643, 0.28957528957528955, 0.3204633204633205, 0.3590733590733591, 0.38223938223938225, 0.42857142857142855, 0.4671814671814672, 0.5212355212355212, 0.5752895752895753, 0.6293436293436293, 0.6756756756756757, 0.6833976833976834, 0.6988416988416989, 0.6988416988416989, 0.7297297297297297, 0.7065637065637066, 0.6756756756756757, 0.722007722007722, 0.7142857142857143, 0.7606177606177607, 0.7837837837837838, 0.861003861003861, 0.9227799227799228, 1.0, 0.9613899613899614, 0.8918918918918919, 0.7915057915057915, 0.7065637065637066, 0.6138996138996139, 0.5057915057915058, 0.4594594594594595, 0.41312741312741313, 0.3667953667953668, 0.3359073359073359, 0.3281853281853282, 0.305019305019305, 0.28185328185328185, 0.25096525096525096, 0.24324324324324326, 0.23552123552123552, 0.22007722007722008, 0.20463320463320464, 0.1891891891891892, 0.18146718146718147, 0.17374517374517376, 0.16602316602316602, 0.1583011583011583, 0.14285714285714285, 0.13513513513513514, 0.11969111969111969, 0.10579150579150579, 0.0918918918918919, 0.077992277992278, 0.06409266409266409, 0.05019305019305019])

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

# Priors to slope 
def log_pdf_normal(slope, sig, mu):
    sl = np(slope)
    logliks = -np.log(sig*(np.sqrt(2*np.pi))) + (-0.5 * (((sl - mu) / sig)**2))
    logliks_total = np.sum(logliks)
    return logliks_total

# Priors to a 

# Priors to b

# Hyper priors to sigma

# Step 3 - PDF for posterior likelihood of the data - white noise model
def log_white_noise(climate, mu_0, sig, slope, time, a, b):
    cl = np.array(climate)
    loglik_climate = -np.log(sig*(np.sqrt(2*np.pi))) + (-0.5 * (((cl - (mu_0 + slope * time + a * co2 + b * ozone)) / sig)**2))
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