// OpenMP parallel 2D advection solver module

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <omp.h>
#include "serAdvect.h" // advection parameters

static int M, N, P, Q;
static int verbosity;

//sets up parameters above
void init_parallel_parameter_values(int M_, int N_, int P_, int Q_, int verb) {
  M = M_, N = N_; 
  P = P_, Q = Q_;
  verbosity = verb;
} //init_parallel_parameter_values()


void omp_update_boundary_1D_decomposition(double *u, int ldu) {
  int i,j;
  int num_threads = omp_get_max_threads();
  int chunk_j = (N + num_threads - 1) / num_threads;
  int chunk_i = (M + 2 + num_threads - 1) / num_threads;

  #pragma omp parallel for schedule(static, chunk_j) default(shared)
  for (j = 1; j < N+1; j++) { //top and bottom halo
    u[j] = u[M * ldu + j];
    u[(M + 1) * ldu + j] = u[ldu + j];
  }

  #pragma omp parallel for schedule(static, chunk_i) default(shared)
  for (i = 0; i < M+2; i++) { //left and right sides of halo 
    u[i * ldu] = u[i * ldu + N];
    u[i * ldu + N + 1] = u[i * ldu + 1];
  }
} 

void omp_update_advection_field_1D_decomposition(double *u, int ldu, double *v, int ldv) {
  int i, j;
  double Ux = Velx * dt / deltax, Uy = Vely * dt / deltay;
  double cim1, ci0, cip1, cjm1, cj0, cjp1;
  calculate_and_update_coefficients(Ux, &cim1, &ci0, &cip1); 
  calculate_and_update_coefficients(Uy, &cjm1, &cj0, &cjp1);

  // printf("%s", "0. Non Parralel \n");
  // for (i=0; i < M; i++)
  //   for (j=0; j < N; j++)
  //     v[i * ldv + j] =
  //         cim1 * (cjm1 * u[(i - 1) * ldu + j - 1] + cj0 * u[(i - 1) * ldu + j] +
  //                 cjp1 * u[(i - 1) * ldu + j + 1]) +
  //         ci0 * (cjm1 * u[i * ldu + j - 1] + cj0 * u[i * ldu + j] +
  //                cjp1 * u[i * ldu + j + 1]) +
  //         cip1 * (cjm1 * u[(i + 1) * ldu + j - 1] + cj0 * u[(i + 1) * ldu + j] +
  //                 cjp1 * u[(i + 1) * ldu + j + 1]);


  // ------------------------------------ PARALLEL PART ----------------------------------
  // 1. maximze Performance 
  printf("1. maximze Performance schedule(static) \n"); 
  #pragma omp parallel for schedule(static) default(shared) private(j) 
  for (i=0; i < M; i++)
    for (j=0; j < N; j++)
      v[i * ldv + j] =
          cim1 * (cjm1 * u[(i - 1) * ldu + j - 1] + cj0 * u[(i - 1) * ldu + j] +
                  cjp1 * u[(i - 1) * ldu + j + 1]) +
          ci0 * (cjm1 * u[i * ldu + j - 1] + cj0 * u[i * ldu + j] +
                 cjp1 * u[i * ldu + j + 1]) +
          cip1 * (cjm1 * u[(i + 1) * ldu + j - 1] + cj0 * u[(i + 1) * ldu + j] +
                  cjp1 * u[(i + 1) * ldu + j + 1]);

  //!!! 2. maximize the number of OpenMP parallel region entry/exits
  // printf("2. maximize the number of OpenMP parallel region entry/exits\n");
  // for (i=0; i < M; i++) {
  //   #pragma omp parallel for default(shared) schedule(static) // high entry/exit overhead.
  //     for (j=0; j < N; j++) 
  //       v[i * ldv + j] =
  //           cim1 * (cjm1 * u[(i - 1) * ldu + j - 1] + cj0 * u[(i - 1) * ldu + j] +
  //                   cjp1 * u[(i - 1) * ldu + j + 1]) +
  //           ci0 * (cjm1 * u[i * ldu + j - 1] + cj0 * u[i * ldu + j] +
  //                  cjp1 * u[i * ldu + j + 1]) +
  //           cip1 * (cjm1 * u[(i + 1) * ldu + j - 1] + cj0 * u[(i + 1) * ldu + j] +
  //                   cjp1 * u[(i + 1) * ldu + j + 1]);
  //    }

  // 3. maximize cache misses involving read operations
  // printf("3. maximize cache misses involving read operations \n");
  // #pragma omp parallel for default(shared) schedule(static,1) private(j)
  // for (i=0; i < M; i++)
  //   for (j=0; j < N; j++) 
  //     v[i * ldv + j] =
  //         cim1 * (cjm1 * u[(i - 1) * ldu + j - 1] + cj0 * u[(i - 1) * ldu + j] +
  //                 cjp1 * u[(i - 1) * ldu + j + 1]) +
  //         ci0 * (cjm1 * u[i * ldu + j - 1] + cj0 * u[i * ldu + j] +
  //                cjp1 * u[i * ldu + j + 1]) +
  //         cip1 * (cjm1 * u[(i + 1) * ldu + j - 1] + cj0 * u[(i + 1) * ldu + j] +
  //                 cjp1 * u[(i + 1) * ldu + j + 1]);

  // 4. maximize cache misses involving write operations
  // printf("maximize cache misses involving write operations \n");
  // #pragma omp parallel for default(shared) schedule(static) private(j) // high entry/exit overhead.
  // for (j=0; j < N; j++)
  //   for (i=0; i < M; i++)
  //     v[i * ldv + j] =
  //         cim1 * (cjm1 * u[(i - 1) * ldu + j - 1] + cj0 * u[(i - 1) * ldu + j] +
  //                 cjp1 * u[(i - 1) * ldu + j + 1]) +
  //         ci0 * (cjm1 * u[i * ldu + j - 1] + cj0 * u[i * ldu + j] +
  //                cjp1 * u[i * ldu + j + 1]) +
  //         cip1 * (cjm1 * u[(i + 1) * ldu + j - 1] + cj0 * u[(i + 1) * ldu + j] +
  //                 cjp1 * u[(i + 1) * ldu + j + 1]);
  // -------------------------------------------------------------------------------------

} //omp_update_advection_field_1D_decomposition()  



void omp_copy_field_1D_decomposition(double *in, int ldin, double *out, int ldout) {
  int i, j;
  int num_threads = omp_get_num_threads();
  #pragma omp parallel for schedule(static, M/num_threads)
  for (i=0; i < M; i++)
    for (j=0; j < N; j++)
      out[i * ldout + j] = in[i * ldin + j];
} //omp_copy_field_1D_decomposition()


// evolve advection over reps timesteps, with (u,ldu) containing the field
// using 1D parallelization
void run_parallel_omp_advection_1D_decomposition(int reps, double *u, int ldu) {
  int r, ldv = N+2;
  double *v = calloc(ldv*(M+2), sizeof(double)); assert(v != NULL);
  printf("run_parallel_omp_advection_1D_decomposition\n");
  for (r = 0; r < reps; r++) {    
    omp_update_boundary_1D_decomposition(u, ldu);
    omp_update_advection_field_1D_decomposition(&u[ldu + 1], ldu, &v[ldv + 1], ldv);
    omp_copy_field_1D_decomposition(&v[ldv + 1], ldv, &u[ldu + 1], ldu);
  } //for (r...)
  free(v);
} //run_parallel_omp_advection_1D_decomposition()


// ... using 2D parallelization
void run_parallel_omp_advection_2D_decomposition_(int reps, double *u, int ldu) {
  int i, j;
  int r, ldv = N+2;
  double *v = calloc(ldv*(M+2), sizeof(double)); assert(v != NULL);
  
  for (r = 0; r < reps; r++) {        
    for (j = 1; j < N+1; j++) { //top and bottom halo
      u[j] = u[M * ldu + j];
      u[(M + 1) * ldu + j] = u[ldu + j];
    }
    for (i = 0; i < M+2; i++) { //left and right sides of halo 
      u[i * ldu] = u[i * ldu + N];
      u[i * ldu + N + 1] = u[i * ldu + 1];
    }

    update_advection_field(M, N, &u[ldu + 1], ldu, &v[ldv + 1], ldv);

    copy_field(M, N, &v[ldv + 1], ldv, &u[ldu + 1], ldu);
  } //for (r...)
  free(v);
} //run_parallel_omp_advection_2D_decomposition()

// ... using 2D parallelization
void run_parallel_omp_advection_2D_decomposition(int reps, double *u, int ldu) {
  int i, j;
  int r, ldv = N+2;
  printf("run_parallel_omp_advection_2D_decomposition_parallel_\n");
  double *v = calloc(ldv*(M+2), sizeof(double)); assert(v != NULL);

  #pragma omp parallel default(shared) num_threads(P*Q) private(i, j, r) 
  {

    int rank = omp_get_thread_num();
    int P0 = rank / Q; // row coordinate
    int Q0 = rank % Q; // column coordinate
  
    // local grid dimensions for each rank
    int M_base = M / P; 
    int N_base = N / Q; 
  
    // Remainders to distribute among first processes
    int M_rem = M % P;
    int N_rem = N % Q;
  
    int m_loc = M_base + (P0 < M_rem ? 1 : 0);
    int M0 = (P0 < M_rem) ? (P0 * (M_base + 1)) : (M_rem * (M_base + 1) + (P0 - M_rem) * M_base);
  
    int n_loc = N_base + (Q0 < N_rem ? 1 : 0);
    int N0 = (Q0 < N_rem) ? (Q0 * (N_base + 1)) : (N_rem * (N_base + 1) + (Q0 - N_rem) * N_base);
  

    for (r = 0; r < reps; r++) {        

    // Halo Exchange Should be done by 1 thread
    #pragma omp single 
    {
      for (j = 1; j < N+1; j++) { // top and bottom halo
        u[j] = u[M * ldu + j];
        u[(M + 1) * ldu + j] = u[ldu + j];
      }
      for (i = 0; i < M+2; i++) { //left and right sides of halo 
        u[i * ldu] = u[i * ldu + N];
        u[i * ldu + N + 1] = u[i * ldu + 1];
      }
    }

    #pragma omp barrier 

      update_advection_field(m_loc, n_loc, 
        &u[(M0 + 1) * ldu + (N0+1)], ldu, 
        &v[(M0 + 1) * ldv + (N0+1)], ldv);

    #pragma omp barrier 

      copy_field(m_loc, n_loc, 
        &v[(M0 + 1) *  ldv + (N0+1)], ldv, 
        &u[(M0 + 1) *  ldu + (N0+1)], ldu);

    #pragma omp barrier 
    } //for (r...)
  }
  free(v);
} //run_parallel_omp_advection_2D_decomposition()


// ... extra optimization variant
void run_parallel_omp_advection_with_extra_opts(int reps, double *u, int ldu) {

} //run_parallel_omp_advection_with_extra_opts()
