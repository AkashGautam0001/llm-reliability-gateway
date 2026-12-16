-- Budgets: settle a reservation: release its estimate, charge what the request cost.
--
-- KEYS[1]              the reservation record
-- KEYS[2]              the index of reservations by expiry
-- KEYS[2+2i-1], [2+2i] budget i's counters: spent, reserved (integers, in nano-dollars)
-- ARGV[1]              the estimate that was reserved, in nano-dollars
-- ARGV[2]              the actual cost, in nano-dollars
-- ARGV[2+i]            budget i's counters' expiry (Unix time, ms), as at the reservation
--
-- Returns 1 if the reservation was released here, 0 if it was already gone.
--
-- The record is the reservation's proof of existence: deleting it and releasing the
-- estimate happen together, so the estimate is released exactly once, here or by the
-- reaper (budget_reap.lua). The cost is charged either way: the money was spent,
-- whether or not the reservation was still held.

local estimate = tonumber(ARGV[1])
local actual = tonumber(ARGV[2])
local budgets = (#KEYS - 2) / 2

local released = redis.call('DEL', KEYS[1])
redis.call('ZREM', KEYS[2], KEYS[1])

for i = 1, budgets do
  local spent_key = KEYS[2 + 2 * i - 1]
  if released == 1 then
    redis.call('DECRBY', KEYS[2 + 2 * i], estimate)
  end
  if actual > 0 then
    redis.call('INCRBY', spent_key, actual)
    -- In case the counter was new: it must still expire with its period.
    redis.call('PEXPIREAT', spent_key, ARGV[2 + i])
  end
end

return released
