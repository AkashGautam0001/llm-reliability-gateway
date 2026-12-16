-- Budgets: release reservations whose request never settled them (it crashed, or its
-- gateway did), atomically, up to a batch at a time.
--
-- KEYS[1]  the index of reservations by expiry (a sorted set of record keys)
-- ARGV[1]  the most reservations to release in this call
--
-- Returns a flat list, three entries per reservation released:
-- {record, request_id, estimate (nano-dollars), ...}
--
-- Each record names its own counters, so this script touches keys it wasn't passed in
-- KEYS. Fine on a single Redis; a cluster would need the keys to share a {hash tag}.
--
-- A record already gone (settled meanwhile, or dropped after its grace period) only
-- leaves the index. A counter already gone (its period ended long ago) isn't touched:
-- DECRBY would bring it back, negative and with no expiry.

local time = redis.call('TIME')
local now_ms = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)
local due = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now_ms, 'LIMIT', 0, tonumber(ARGV[1]))

local reaped = {}
for _, record in ipairs(due) do
  local fields = redis.call('HMGET', record, 'estimate', 'request_id', 'reserved_keys')
  local estimate = fields[1]
  if estimate then
    for reserved_key in string.gmatch(fields[3] or '', '%S+') do
      if redis.call('EXISTS', reserved_key) == 1 then
        redis.call('DECRBY', reserved_key, estimate)
      end
    end
    redis.call('DEL', record)
    table.insert(reaped, record)
    table.insert(reaped, fields[2] or '')
    table.insert(reaped, estimate)
  end
  redis.call('ZREM', KEYS[1], record)
end

return reaped
