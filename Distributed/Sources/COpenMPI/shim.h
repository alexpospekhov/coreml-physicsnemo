#pragma once
#include <mpi.h>

// Clang's Swift importer cannot express the predefined MPI handle macros.
static inline MPI_Comm pn_world(void) { return MPI_COMM_WORLD; }
static inline int pn_errors_return(MPI_Comm c) { return MPI_Comm_set_errhandler(c, MPI_ERRORS_RETURN); }
static inline int pn_counts(MPI_Comm c, int local, int *all) {
    return MPI_Allgather(&local, 1, MPI_INT, all, 1, MPI_INT, c);
}
static inline int pn_sum(MPI_Comm c, const float *x, float *y, int n) {
    return MPI_Allreduce(x, y, n, MPI_FLOAT, MPI_SUM, c);
}
static inline int pn_gather(MPI_Comm c, const float *x, int n, float *y, const int *sizes, const int *offsets) {
    return MPI_Allgatherv(x, n, MPI_FLOAT, y, sizes, offsets, MPI_FLOAT, c);
}
static inline int pn_boundary(MPI_Comm c, float send, int to, float *receive, int from, int tag) {
    return MPI_Sendrecv(&send, 1, MPI_FLOAT, to, tag, receive, 1, MPI_FLOAT, from, tag, c, MPI_STATUS_IGNORE);
}
static inline int pn_exchange(MPI_Comm c, const float *x, const int *send, const int *sdisp,
                              float *y, const int *recv, const int *rdisp) {
    return MPI_Alltoallv(x, send, sdisp, MPI_FLOAT, y, recv, rdisp, MPI_FLOAT, c);
}
static inline int pn_bcast_ints(MPI_Comm c, int *values, int count) {
    return MPI_Bcast(values, count, MPI_INT, 0, c);
}
static inline int pn_bcast_bytes(MPI_Comm c, unsigned char *values, int count) {
    return MPI_Bcast(values, count, MPI_BYTE, 0, c);
}
