#!/bin/bash
# chain.sh WAITPID jobs.txt NPROC : start queue after WAITPID exits
while kill -0 $1 2>/dev/null; do sleep 15; done
exec ./runq.sh $2 $3
