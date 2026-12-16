-- Budgets: reserve a request's worst-case cost against every budget it is subject to,
-- or against none of them, atomically.
--
-- KEYS[1]              the reservation record to write (a hash)
-- KEYS[2]              the index of reservations by expiry (a sorted set), for the reaper
-- KEYS[2+2i-1], [2+2i] budget i's counters: spent, reserved (integers, in nano-dollars)
-- ARGV[1]              the estimate, in nano-dollars
-- ARGV[2]              how long until the reservation counts as abandoned, in milliseconds
-- ARGV[3]              the request id, kept on the record for the logs
-- ARGV[3+2i-1]         budget i's cap, in nano-dollars
-- ARGV[3+2i]           budget i's counters' expiry (Unix time, ms): end of period + grace
--
-- Returns {1} if reserved, or {0, i, left} for the first budget i the estimate doesn't
-- fit in, with `left` (cap - spent - reserved, never below 0) in nano-dollars.
--
-- All or nothing: every budget is checked before any is touched, so a request refused
-- by its tenant's monthly budget holds nothing of its key's daily one. Under the same
-- script no other command can run between the check and the increment, so two gateway
-- instances can never both take the last dollar.
--
-- Every key must live on the same Redis node: true for a single Redis, not for a
-- cluster (that would need the keys to share a {hash tag}).

-- The record outlives its expiry by this much, so the reaper still finds it to read
-- what to release. Past it Redis drops the record anyway, should no reaper ever run.
local RECORD_GRACE_MS = 86400000

local estimate = tonumber(ARGV[1])
local ttl_ms = tonumber(ARGV[2])
local budgets = (#KEYS - 2) / 2

for i = 1, budgets do
  local spent = tonumber(redis.call('GET', KEYS[2 + 2 * i - 1]) or '0')
  local reserved = tonumber(redis.call('GET', KEYS[2 + 2 * i]) or '0')
  local cap = tonumber(ARGV[3 + 2 * i - 1])
  if spent + reserved + estimate > cap then
    return {0, i, math.max(0, cap - spent - reserved)}
  end
end

local reserved_keys = {}
for i = 1, budgets do
  local spent_key = KEYS[2 + 2 * i - 1]
  local reserved_key = KEYS[2 + 2 * i]
  redis.call('INCRBY', reserved_key, estimate)
  -- A period's counters outlive it by a grace period, then Redis drops them: the next
  -- period has keys of its own and starts from zero.
  local expire_at = ARGV[3 + 2 * i]
  redis.call('PEXPIREAT', spent_key, expire_at)
  redis.call('PEXPIREAT', reserved_key, expire_at)
  reserved_keys[i] = reserved_key
end

-- What the reaper needs to release the reservation if the request never settles it.
redis.call('HSET', KEYS[1],
  'estimate', estimate,
  'request_id', ARGV[3],
  'reserved_keys', table.concat(reserved_keys, ' '))
redis.call('PEXPIRE', KEYS[1], ttl_ms + RECORD_GRACE_MS)

-- Indexed by when it counts as abandoned, on Redis's clock (the reaper reads the same).
local time = redis.call('TIME')
local now_ms = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)
redis.call('ZADD', KEYS[2], now_ms + ttl_ms, KEYS[1])

return {1}
