/**
 * Resolve on the next task, after the messages already queued for this worker,
 * so a pending `threshold` command runs before the caller resumes. A microtask
 * (`Promise.resolve`) would resume first. `setTimeout(0)` would also work, but
 * browsers clamp nested timeouts to 4 ms, which adds up over hundreds of yields.
 */
export function nextTask(): Promise<void> {
  return new Promise((resolve) => {
    const { port1, port2 } = new MessageChannel()
    port1.onmessage = () => {
      port1.close()
      resolve()
    }
    port2.postMessage(undefined)
  })
}
