# ----------------------------- MCMC algorithm for normal distribution ------------------------------------------- #

#Our goal: estimate the mean and standard deviation of body sizes in pandas.

# --------------------- DATA AND FUNCTIONS PREPARATION -------------------- #

#Importing packages
import numpy as np
import csv
from scipy.special import gamma

#Defining our data and output storage:
panda = np.array([84.74, 84.88, 94.60, 96.37, 102.93, 109.11, 125.76])

#path to output directory:
outfile = "mcmc_pandas_normal.txt"
logfile = open(outfile, 'w', newline='')
results_MCMC = csv.writer(logfile, delimiter= '\t')
results_MCMC.writerow (["iteration", "posterior", "likelihood", "prior", "mu", "std"])
logfile.flush() #this will tell python to write to the file whenever it is being stated in the code

# Step 1 - Propose new values for our parameters

# windowsize - defining a sliding window
# when calling function specify whether x = 100 or 5
# windowsize = 40

def sliding_window(x, windowsize):
    lower = x - 0.5 * windowsize
    upper = x + 0.5 * windowsize
    new_parameter = np.random.uniform(lower,upper) #random uniform function
    log_hastings_ratio = 0
    return new_parameter, log_hastings_ratio

# Step 2 - Calculating prior probabilities

# a - Priors to mu

#Probable restrictions to the weight of a panda:
#positive, between 10 and 1000 kg
#the mu distriburion is a uniform
# a = 10 e b = 1000, x = mu

def log_pdf_uniform(x,a,b):
    ls = np.array(x) # array = lista de números tipo float
    if np.max(ls) < b and np.min(ls) > a:
        # create list of lik values of length n_items
        try: 
            n_items = len(ls)
        except:
            n_items = 1
        loglik_mu = [ - np.log(b - a)] * n_items #esse código gera uma lista de lokliks
        loglik_mu_total = np.sum(loglik_mu) #aí aqui você soma eles
    else:
        loglik_mu_total = -np.inf
    return loglik_mu_total

        
# b - Priors to sigma 

#Probable restrictions to the variance of weight among pandas:
#positive
#the std distribution is a gamma -- 

#a = 2
#b = 0.01
#x = sigma

def log_pdf_gamma(x,a,b):
    ls = np.array(x)
    loglik_std = a * np.log(b) - np.log(gamma(a)) + (a - 1) * np.log(ls) - b * ls   
    loglik_total_std = np.sum(loglik_std) # sum up loglik values to get lik of whole data
    return loglik_total_std
    
# Step 3 - Calculating the posterior likelihood of the data

# a - Normal function

#p = panda data
#mu e std = given from steps above

def log_pdf_normal(p,mu,std):
    lsp = np.array(p)
    loglikp = -np.log(std*(np.sqrt(2*np.pi))) + (-0.5 * (((lsp - mu) / std)**2))
    loglikp_total = np.sum(loglikp)
    return loglikp_total

    
# -------------------------- MCMC SETTINGS ------------------------------------- #

# Defining current/initial parameters
current_mu = 100
current_sig = 5

# boundaries of the uniform prior on mu
minMu = 10
maxMu = 1000
# shape and rate parameters of the gamma prior on sigma
shapeSig = 2
rateSig = 0.01

#Initial likelihoods and priors
current_lik = log_pdf_normal(panda, current_mu, current_sig)
current_prior = log_pdf_uniform(current_mu, minMu, maxMu) + log_pdf_gamma(current_sig, shapeSig, rateSig)
current_posterior = current_lik + current_prior
        
# MCMC run settings ------------------------------------
n_iterations = 100000
sampling_freq = 100 # write to file every n iterations
print_freq = 5000 # print to screen every n iterations
# Below we define the window sizes for our updating function. These are values you can (and should) fine tune to reach better convergence.
windowsize_mu = 40
windowsize_sig = 20
window_size_update_mu = 0.1
window_size_update_sig = 0.1 # o quanto você vai variar dentro do window size

# MCMC loop
for iteration in range(n_iterations):
    #propor novos parametros:
    new_mu, hastings_ratio_mu = sliding_window(current_mu, windowsize_mu)
    new_sig, hastings_ratio_sig = sliding_window(current_sig, windowsize_sig)
    new_sig = abs(new_sig) #sigma cannot be negative
    hastings_ratio = hastings_ratio_mu + hastings_ratio_sig
    #calculating new posteriors inside the loop:
    new_lik = log_pdf_normal(panda, new_mu, new_sig)
    new_prior = log_pdf_uniform(new_mu, minMu, maxMu) + log_pdf_gamma(new_sig, shapeSig, rateSig)
    new_posterior = new_lik + new_prior

# ACCEPTANCE CONTITIONS -------------------------------------------------------------------------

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