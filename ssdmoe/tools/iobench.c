// iobench: random pread throughput on a file with F_NOCACHE. usage: iobench FILE threads chunk_kb seconds
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
static const char *path; static size_t chunk; static off_t fsize; static double secs; static volatile long long total;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void *run(void *a){
  int fd=open(path,O_RDONLY); fcntl(fd,F_NOCACHE,1); fcntl(fd,F_RDAHEAD,0);
  void *buf; posix_memalign(&buf,16384,chunk); long long my=0; double t0=now();
  while(now()-t0<secs){ off_t off=((off_t)arc4random_uniform((uint32_t)((fsize-chunk)/16384)))*16384;
    ssize_t r=pread(fd,buf,chunk,off); if(r<=0)break; my+=r; }
  __sync_fetch_and_add(&total,my); close(fd); free(buf); return NULL; }
int main(int c,char**v){ path=v[1]; int nt=atoi(v[2]); chunk=(size_t)atoi(v[3])*1024; secs=atof(v[4]);
  struct stat st; stat(path,&st); fsize=st.st_size; pthread_t t[64]; double t0=now();
  for(int i=0;i<nt;i++)pthread_create(&t[i],0,run,0); for(int i=0;i<nt;i++)pthread_join(t[i],0);
  printf("threads=%2d chunk=%5zuKB  %.2f GB/s\n",nt,chunk/1024,total/(now()-t0)/1e9); return 0; }
