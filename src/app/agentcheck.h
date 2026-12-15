#ifndef MH_AGENTCHECK_H
#define MH_AGENTCHECK_H

/* Checks the agent surface on the tiny generated model: the four tools, the
 * k/v cache growth, and chat compression. No model file and no network needed.
 * Returns the number of failures (0 is a pass). */
int run_agentcheck(void);

#endif
